# How crowdsim works

This is a guided tour of `crowdsim.c`, in the order the file is written. Each part explains
**what** the code does, **why** it does it that way, and **where** to look (function names you can
search for). Read it with the source open next to it.

- [0. The shape of the program](#0-the-shape-of-the-program)
- [1. Basics](#1-basics)
- [2. Random numbers](#2-random-numbers)
- [3. The game engine: cliffs, regimes, exact thresholds](#3-the-game-engine-cliffs-regimes-exact-thresholds)
- [4. The crowd model](#4-the-crowd-model)
- [5. The config file](#5-the-config-file)
- [6. Rooms: the trick that makes the optimiser fast](#6-rooms-the-trick-that-makes-the-optimiser-fast)
- [7. Scoring a portfolio](#7-scoring-a-portfolio)
- [8. Reporting helpers: regimes, consistency, coin flips](#8-reporting-helpers-regimes-consistency-coin-flips)
- [9. The modes](#9-the-modes)
- [10. Tests](#10-tests)
- [11. Design decisions and trade-offs](#11-design-decisions-and-trade-offs)

---

## 0. The shape of the program

```mermaid
flowchart TD
  main["main(): parse flags, load config"] --> M{--mode}
  M -->|replay| R1[mode_replay]
  M -->|prior| R2[mode_prior]
  M -->|calibrate| R3[mode_calibrate]
  M -->|optimise| R4[mode_optimise]
  M -->|sensitivity| R5[mode_sensitivity]
  M -->|test| R6[run_tests]
  R2 --> RS[roomset_build]
  R4 --> RS
  R5 --> RS
  RS --> DW[draw_weights: crowd mix for this room]
  DW --> DP[draw_players: n allocations]
  DP --> RF[room_finish: totals, switchable cliffs, sorted values]
  R2 --> EP[eval_portfolio]
  R4 --> OC[optimise_core] --> EP
  R5 --> OC
  R3 --> AD[abc_draw: mix, pre-screen, room, tests]
```

The program is one file because the brief asked for one. It is still split into 11 numbered
sections. Each section only uses the ones above it, so you can read top to bottom without
forward references.

## 1. Basics

Constants (`MAXA`, `MAXF`, …) cap the sizes so almost everything can live in fixed-size arrays.
That keeps the code free of allocation bookkeeping. Two constants matter for correctness:

| Constant | Value | Meaning |
|---|---|---|
| `MSCALE` | 10,000 | multipliers are stored as integers: 1.5x → 15,000 |
| `BP` | 10,000 | shares are compared in basis points: 20% → 2,000 |

`OMP(...)` is a macro that becomes `_Pragma("omp ...")` when compiled with `-fopenmp` and nothing
otherwise. The same source therefore compiles cleanly with and without OpenMP, and with
`-Wall -Wextra -pedantic` (no "unknown pragma" warnings).

## 2. Random numbers

**`rng_u64`, xoshiro256\*\*.** This is a small, fast generator with 256 bits of state. The unit
tests check its first three outputs against the reference algorithm (11520, 0, 1509978240 from
the state {1, 2, 3, 4}).

**`rng_init(seed, stream, index)`, one stream per room.** Every simulated room gets its own
generator, derived from `(seed, stream, room index)` by hashing with splitmix64. This one design
choice gives two properties:

- **Common random numbers (CRN).** Room 17 is the same room no matter which portfolio you score
  in it. When you compare `0/0/67/33/0` with `0/0/68/32/0`, the comparison isn't drowned by the
  luck of drawing different rooms.
- **Thread independence.** A room's content depends only on its index, never on which thread
  built it or when. `make single` and the OpenMP build print identical numbers, and CI checks
  this.

The stream ids (`STREAM_PRIOR`, `STREAM_SEARCH`, `STREAM_VALID`, …) keep different purposes
independent. The selection and report rooms in `optimise` are genuinely fresh, not a re-run of the search
rooms.

**Samplers:**

- `rng_normal`: Box–Muller, keeping the second normal of each pair.
- `rng_gamma`: Marsaglia–Tsang (2000) for shape ≥ 1. For shape a < 1 it uses the standard boost
  Gamma(a) = Gamma(a+1) · U^(1/a). Small shapes matter here because Dirichlet weights over 28 AI
  archetypes have α ≈ 0.4–1.
- `rng_dirichlet`: independent Gammas, normalised. A category with α = 0 is exactly 0, which is
  how "this archetype never puts coins in Reindeer" is expressed.
- `rng_multinomial`: 100 categorical draws. N is the coin count, so this is cheap and obviously
  exact; no binomial-splitting tricks are needed.

## 3. The game engine: cliffs, regimes, exact thresholds

A **cliff** is one threshold test: "the room's share of asset X is above p%". Day 6 has four:

```
melt       Snowcoins > 20%      toy_crowd  Toy > 25%
ins_crowd  Insurance > 15%      stampede   Reindeer > 40%
```

A **regime** is the set of crossed cliffs, written as a bit mask: `melt + toy_crowd + ins_crowd`
is `0b0111`. With F cliffs there are 2^F regimes, and **each regime fixes every multiplier**.
`game_finish()` therefore precomputes `mult[regime][asset]` once:

```c
for each regime m:
    start from the base multipliers
    for each rule, in file order:            /* "the last matching rule wins" */
        if every condition of the rule holds in m: set that asset's multiplier
```

The rule language stays simple (each rule is "asset = multiplier if conditions"), yet it can still
express cross-asset logic. Insurance's three-way payout is just two rules:

```
rule Insurance = 4 if Snowcoins > 20
rule Insurance = 2 if Snowcoins > 20 and Insurance > 15     # later rule wins
```

**Exact thresholds (`cliff_on`).** "Share > 20%" is tested as

```
BP * asset_total  >  bp * room_total        i.e.  10000 * snow  >  2000 * 47000
```

using 64-bit integers. This is the spec's "100 × asset_total vs pct × room_total", in basis points
so that a 15.5% threshold also works. **Exactly 20.0% does not melt**, and a unit test checks it.
Floating-point shares would make 9400/47000 = 0.2 a coin flip of rounding.

**Exact values (`value_of`).** A portfolio's value is Σ coins × multiplier with the multipliers
scaled by 10,000, so 110.5 coins is the integer 1,105,000. Ties ("2 players tied with you") are
then exact equality, never `fabs(a - b) < eps`.

## 4. The crowd model

**Archetypes** (`Arch`) are the kinds of player. Each has a **kind**:

| kind | what one player of this kind submits |
|---|---|
| `exact` | the allocation, verbatim (copied an AI answer, all-in, equal split) |
| `jitter` | the allocation plus Gaussian noise (sd = `param` coins) on its **non-zero** entries, clamped at 0 and re-rounded to 100 by largest remainder; zeros stay zero ("people tweak the AI's numbers but rarely add an asset") |
| `dirich` | a Dirichlet-multinomial centred on the allocation, with concentration `param`: a fuzzy style such as "Candy-heavy" |
| `random` | Dirichlet(1,…,1), then multinomial to 100: no plan at all |

**Groups and the two-level Dirichlet prior.** Archetypes belong to groups (`ai`, `allin`, `human`,
`random`). Uncertainty about the crowd is drawn afresh for **every simulated room**:

```
group shares        g ~ Dirichlet(conc_groups × prior group shares)         e.g. 0.55/0.125/0.2/0.125
within group G      u ~ Dirichlet(conc_within × prior archetype weights)
archetype weight    w_k = g[group of k] × u_k
each player         picks an archetype with probability w_k, then draws an allocation from it
```

This is `mixdist_prior` → `mix_draw` → `mix_to_weights`, wrapped as `crowd_draw_weights`. The first
level answers "how AI-driven is this room?" and the second "which AI answers went viral in it?".
The concentrations say how sure you are: with `conc_groups 40`, the all-in share has mean 12.5% and
a 90% range of about 5–22% (printed by `print_crowd_prior`). The sensitivity mode overrides a
group's mean share and rescales the others (`set_group_share`).

**Largest-remainder rounding (`round_to_total`).** Scaling noisy numbers to 100 and rounding each
one does not, in general, sum to 100. Instead we floor every entry and hand the leftover coins to
the largest fractional parts. An entry of exactly 0 has fractional part 0, so it never receives a
coin; a fuzz test checks 100,000 random cases.

**Moments for the pre-screen (`crowd_finish`).** For each archetype the code stores E[coins] and
E[coins²] per asset. These are exact for `exact` archetypes and estimated from 20,000 draws for
the others, with a fixed seed. Section 9 uses them to skip hopeless ABC draws.

## 5. The config file

A day is one text file with three sections: `[game]` (rules), `[crowd]` (who plays) and
`[observed]` (what happened). The parser (`config_parse`) is deliberately boring: read a line,
strip `#` comments, put spaces around `< > =` (`space_ops`), so that `Toy>25` and `Toy > 25` read
the same, split into words, and dispatch on the first word.

Some details worth knowing:

- **Numbers are parsed exactly** (`parse_fixed`): "1.5" becomes 15,000 with no floating point.
  Thresholds may have up to 2 decimals (20.05% is fine); "20.005" is rejected because it's finer
  than a basis point.
- `<=` and `<` are stored as the *negation* of `>` and `>=` (`parse_cond`). "Lottery < 10" is
  therefore the same cliff as "Lottery >= 10", only wanted off. Each threshold is one cliff, and
  regimes stay a clean bit mask.
- Asset names match case-insensitively, and a unique prefix is enough (`Snow` for `Snowcoins`).
- `ai <name> <allocation>` is shorthand for two archetypes: `name` (exact) and `name~` (tweaked).
  `allin w1 … wA` makes one all-in archetype per asset. Pasting tonight's AI answers is then one
  line each.
- Errors name the file and line: `days/day07.cfg:41: '0/0/50/40' is not 5 whole numbers separated by '/'`.

The Day 6 config is compiled into the binary (`DAY6_CONFIG`) so it runs with no files. The repo's
`days/day06.cfg` is exactly `./crowdsim --dump-config`, and `make check-config` (run in CI) diffs
the two so they can never drift apart.

## 6. Rooms: the trick that makes the optimiser fast

The optimiser scores ~317,000 portfolios against the same 1,500 rooms: about 475 million
(portfolio, room) pairs. Each pair must be cheap, so everything that does not depend on *your*
portfolio is computed once per room in `room_finish()`.

**You are part of the room.** A room has n − 1 = 469 *others* plus your seat. The others' coins are
fixed, but **your 100 coins can tip a cliff** if the others left it within 100 coins:

```
others hold 9,350 Snowcoins of 47,000 room coins.  Melt needs > 9,400.
your Snowcoins:  0..50  -> frozen          51..100 -> melted
```

For each cliff, `room_finish` finds the smallest k such that "your coins in that asset ≥ k"
crosses it:

- k = 0: crossed whatever you do (goes into `base_mask`);
- k > 100: never crossed;
- otherwise the cliff is **switchable** at k (stored in `sw_cliff`, `sw_k`).

Usually 0 or 1 cliffs are switchable. For each combination of switchable cliffs (a "block"; 2^ns
of them) the room stores the **others' final values, sorted**. Scoring a portfolio in a room is
then three steps (`eval_portfolio`):

1. `room_block`: from your coins, which block (and so which regime) applies;
2. `value_of`: your value in that regime;
3. `room_lohi`: how many others are strictly below you (`lo`) and how many are not above you
   (`hi`).

**Rank lookup table.** Values on Day 6 are all multiples of 0.5 coin between 0 and 500 (the gcd
of all multipliers is 0.5), so there are only 1,001 possible values. `room_finish` therefore also
builds a per-block table, value → (lo, hi), in one merge pass over the sorted array. Step 3 then
becomes a single memory read instead of two binary searches. If a game had too many possible
values (`TAB_MAX`), the code falls back to `lower_bound_i64` / `upper_bound_i64`. A unit test
checks that the table and the binary search agree on all 1,001 values.

**The all-crowd room.** `full[]` and `full_mask` describe the room with one more *crowd* player
in your seat. Forecasts ("P(melt)") use this, because they are about the crowd, not about what
you play.

`roomset_build` builds R rooms in parallel; each room uses only its own random stream.

## 7. Scoring a portfolio

```
rank      score = 100 × (lo + 0.5 × (hi − lo)) / (n − 1)        # ties count half
value     score = your final value in coins
relative  worst → 0, median → 50, best → 100, linear in between (median includes you)
```

`eval_portfolio` scores one portfolio in every room and summarises:

- mean and Monte Carlo standard error;
- p10 / p50 / p90 by `select_kth`, a quickselect with a **three-way partition**. Rank scores take
  relatively few distinct values, so many rooms give exactly the same score, and a two-way
  partition degrades to quadratic time on heavy ties;
- P(top 10%): rank = 1 + players strictly above you, top 10% means 10 × rank ≤ n;
- P(score ≥ 90), computed with integers (10·lo + 5·ties ≥ 9·m) to avoid 89.99999 vs 90 surprises;
- optionally the score in each regime (`reg_sum`, `reg_n`), which drives the regime tables and the
  consistency check.

## 8. Reporting helpers: regimes, consistency, coin flips

- **`observed_mask`** turns the published shares into a regime, and is careful about rounding.
  "20.6%" means 20.55–20.65%, so a cliff is only certain if that whole interval is on one side. A
  published "20.0%" is flagged as too close to call.
- **`consistency_check`** flags holdings you should probably move. For each asset you hold (≥ 5
  coins), it moves *all* of them into each other asset and re-scores every room
  (`score_in_room`). It warns if some move does better in ≥ 90% of rooms (a higher score, or the
  same score with a higher value) **and** raises the average score. The second condition matters:
  a move that wins a little in 95% of rooms but loses a lot in the other 5% is not a mistake. The
  warning prints the average change. Because your coins are part of the room, a
  move that tips a cliff counts with its real effect. This is the Day 6 lesson made automatic: with
  P(melt and Insurance > 15%) = 0.95, moving 53 Candy into Insurance does better in 95% of rooms,
  and the check says so. *History:* the first version compared multipliers with your coins frozen,
  so in a two-asset test it recommended a move that crossed a cliff and cut the payout from 30 to
  4. A later version counted wins but not their size. All three cases are unit tests now.
- **`paired_diff`** gives the mean score difference between two portfolios over the same rooms,
  with its paired standard error. Shared rooms make most of the noise cancel, so "is #1 really
  better than #2?" has an answer (Day 6: +0.13 ± 0.015).
- **`built_for`** lists the regimes in which a portfolio scores above its own average, with their
  total probability. In other words: what this portfolio is betting on.
- **`report_coin_flips`** / **`is_coin_flip`**: a cliff is a *coin flip* when it is crossed in
  20–80% of rooms. A cliff whose median share is near the threshold but whose outcome is
  (nearly) certain, such as a crowd that sits at 26% against 25% in every room, is reported as
  "near the cliff, but decided". The first version judged by distance alone and could call a
  certainty a coin flip.
- **`rank_ties`** inverts a published rank and score. With competition ranking
  (rank = 1 + players above you), it tries every possible tie count t and keeps the ones that
  reproduce the score after rounding. For 190th of 470 at 59.5, only t = 2 works.

## 9. The modes

### replay

`mode_replay` contains no simulation, just arithmetic. It decides the regime from the published
shares, prints the multipliers, values a list of plans (yours, the best, the common answers, every
AI answer) and runs the checks: your value matches, the best value matches, and the average
allocation (in coins, converted to % of the coin total) matches the shares. "The most any plan
could make in this regime" is printed as *information*, not a check: the published best is the
best *submitted* plan, and an unsubmitted one could pay more. It exits non-zero if any check fails,
so CI can run it.

### prior

`mode_prior` builds 4,000 rooms from the **prior** (no knowledge of the answer) and reports:

- each cliff's probability with its standard error √(p(1−p)/R);
- the joint probability of every regime that occurred;
- how likely the real outcome was: P(real regime), and P(all five shares within 1.5 points);
- each asset's share distribution (mean, p5, p50, p95) and its distance from the nearest cliff;
- for each portfolio: mean, p10/p50/p90, P(top 10%), P(score ≥ 90), and the expected score in
  each regime.

There are two kinds of regime in that output. The forecast tables use the **all-crowd room** (a crowd
player in your seat). The per-portfolio table uses the regime **with that portfolio's own coins**,
which can differ: 100 coins on one asset can push it over a cliff by themselves. So the
per-portfolio table has a column for every regime that occurs in ≥ 1% of rooms for *any*
portfolio, not only the common all-crowd ones.

### calibrate: rejection ABC

`mode_calibrate` asks which crowd mixes could have produced the real room:

```
repeat D times (in parallel; draw d uses stream (STREAM_ABC, d)):
    draw a crowd mix from the prior                         crowd_draw_weights
    pre-screen: is its EXPECTED room hopeless?              abc_prescreen
    simulate a room of 470 players                          draw_players
    accept if  every share within ±1.5 points               abc_draw
           and the regime is the real one
           and each listed common answer's count is within 2·sqrt(real) + 2
```

The accepted mixes are draws from the posterior. Their **number is itself a result**: the
fraction accepted estimates how likely a room like the real one was under the prior (Day 6:
1 in 626).

**The pre-screen** is a pure speed-up. From the archetype moments (section 4), a mix implies each
share's mean μ and standard deviation σ = √(Var/n) for an n-player room, plus the expected number
of exact copies of every exact archetype. A mix more than 4σ from passing is skipped without
simulating 470 players. That changes the result with probability around 10⁻⁴ per draw. On Day 6
it skips 95,382 of the 400,000 draws (24%).

**Two passes.** Pass 1 records only accept/reject per draw (one byte each). Pass 2 re-simulates
just the accepted draws, which is cheap and exactly reproducible because each draw has its own
stream, and records their details: shares, counts, ranks, the weight vector. Memory stays at one
byte per draw no matter how many draws you ask for.

**Checks reported:** the shares and counts of the accepted rooms against the real ones, the
largest *other* duplicate group, where a 110.5-coin plan ranks, and whether 100 Insurance is on
top. Two optional tests can be added to the acceptance rule: `--abc-dupes 1` and `--abc-rank 1`.

### optimise

`optimise_core` searches **the whole simplex**, every integer split of 100 coins including the
all-in corners. This was the actual Day 6 mistake: never searching outside the neighbourhood of
an earlier answer.

1. **Coarse.** Every split in steps of `--step` (316,251 at step 2), via `simplex_enumerate`
   ("stars and bars": C(100/step + A − 1, A − 1) splits). They are scored in parallel on the same
   CRN rooms.
2. **Refine.** Every step-1 split within ±step/2 coins (per asset) of the top 30 by mean **and**
   the top 30 by p10 (`box_rec`).
3. **Polish.** A one-coin hill-climb (`polish`): move one coin from asset i to asset j, take the
   best improving move, repeat. It runs from the top 5 by each objective.
4. **Frontier.** `store_near_frontier` keeps every evaluated portfolio that no other beats by
   ≥ 2 points on *both* mean and p10 on the search rooms (Day 6: 3,258). That's the frontier plus
   its near-misses, because a portfolio just behind the frontier on noisy rooms may be on it on
   fresh ones. They are all re-scored on the selection rooms, and `store_frontier` takes the exact
   frontier there (Day 6: 51, from `0/0/67/33/0` to `62/0/26/11/1`). A brute-force re-score of all
   317,484 evaluated portfolios finds the same 51; on Day 6 even a 0.5-point margin was enough.
5. **Select, then report.** The finalists are the top-k by each objective, the selection-room
   frontier, your plan and the ex-post best. They are scored on two more independent sets
   of rooms. The **selection** rooms rank them and pick the winners; the **report** rooms give
   every number printed. The best of 317,000 noisy estimates is biased upward (the winner's
   curse). If the rooms that picked the winner also reported its score, part of that bias would
   remain, and a third, untouched batch removes it. `paired_diff` then says whether #1 really beats
   #2, and how far the winners are from your plan.

Every evaluated portfolio goes into `Store`, an open-addressing hash table keyed by the
allocation's integer code (`alloc_code`). That way nothing is evaluated twice, and "your plan is
beaten by 24,722 of 317,485 evaluated portfolios" is a simple count.

The printed **Pareto front** is the frontier of the finalists, with selection-room and report-room
numbers side by side. After the tables, each winner gets `built_for` and `consistency_check`.
*History:* the first version built the frontier from the top-15 shortlists alone, which hid most of
it, and quoted the winners' scores from the same rooms that picked them.

### sensitivity

`mode_sensitivity` re-runs the optimiser under 12 crowd assumptions:
- the baseline;
- all-in share 5/10/20%;
- AI share 40/60/80%;
- both Dirichlet concentrations ×¼, ×½, ×2 and ×4 (the same average crowd, more or less
  room-to-room variation);
- a fixed mix (every room gets the average crowd).

Every scenario uses the **same random streams**, so the scenarios differ only by the crowd model,
not by luck. Each scenario's winners are re-scored on fresh rooms. The table includes P(the regime
that actually happened) when `[observed]` is present, and lists the coin-flip cliffs (crossed in
20–80% of rooms).

## 10. Tests

`run_tests` holds 48 named checks, each printed as `ok` or `FAIL (line N)`. Most of them pin down
a promise this document makes, for example: 20.0% doesn't melt, ties count half, your 51st
Snowcoin melts a room at 9,350, and the table equals the binary search. When you change the code,
`make test` tells you which promise you broke.

## 11. Design decisions and trade-offs

- **Integers for thresholds and values; doubles only for statistics.** Every "is this exactly on
  the cliff?" or "is this a tie?" question is answered exactly. Only means and quantiles are
  floating point.
- **Precompute per room, not per portfolio.** Moving work out of the (portfolio × room) loop is
  what turns hours into seconds. One coarse pass is 474 million evaluations at roughly 23 ns each
  on one core.
- **Rejection ABC rather than something cleverer.** An adaptive importance-sampling ABC (pilot
  rounds that fit a Dirichlet proposal, then prior/proposal weights) was implemented and measured
  on Day 6. It gave an effective sample of 64 in 23 s, against 336 in 11 s for plain rejection
  with the pre-screen. A single Dirichlet can't fit a posterior over 41 archetype weights well, so
  the importance weights were very uneven. It was removed: simpler, faster and easier to explain.
- **Duplicate test off by default.** "No other answer sent by more than 6 players" is real
  information, but the crowd model can't satisfy it easily (it makes too many identical answers),
  and enforcing it makes acceptance about 130 times rarer (5 mixes accepted out of 400,000 draws instead of 639). It is reported as a predictive check
  and available as `--abc-dupes 1`. It's one of the clearest signs of where the model should
  improve.
- **Model uncertainty over simulation noise.** Monte Carlo standard errors only measure noise
  *within* one crowd model. The sensitivity mode therefore also scales the Dirichlet concentrations
  and tries a fixed crowd, which moves P(the real Day 6 outcome) from 0.13 to 0.20. Its Monte Carlo
  error is ±0.006.
- **One file.** This was a requirement of the brief. The numbered sections and "use only what's
  above you" ordering are what keep it readable.
