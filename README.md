# crowdsim

**A Monte Carlo simulator for "crowd-dependent payoff" puzzles, in one C11 file.**

Every player splits 100 coins across a few assets. What each asset pays depends on what share of
*all* the room's coins went into it. Players are ranked by final value, so you are really betting
on what everybody else will do. `crowdsim` simulates thousands of plausible rooms. It then:

1. **replays** a past day exactly and checks it against the published results;
2. **forecasts** every outcome before the reveal, with Monte Carlo standard errors;
3. **calibrates** the crowd model to what actually happened, using approximate Bayesian computation;
4. **searches every integer allocation** for the best mean score and the best bad-day score;
5. **stress-tests** that answer against different crowd mixes.

It was built for ISTC Advent of Quant Day 6, the *North Pole Commodity Exchange*. The game, the
crowd and the observed results all live in a small text file, so a new puzzle of the same kind
needs a new config, not new code.

```
make && ./crowdsim --mode test      # 48 checks, < 1 s
./crowdsim --mode optimise          # whole simplex: 317k portfolios x 1,500 rooms in ~6 s on 2 cores
```

---

## Contents

- [The puzzle](#the-puzzle-day-6)
- [Quick start](#quick-start)
- [What it found on Day 6](#what-it-found-on-day-6)
- [How it works](#how-it-works) (the full walkthrough is in [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md))
- [Using it for a new day](#using-it-for-a-new-day) (step by step in [`docs/NEW_DAY.md`](docs/NEW_DAY.md))
- [Command line](#command-line)
- [Project layout](#project-layout)
- [Tests and reproducibility](#tests-and-reproducibility)
- [Assumptions, and where the model is weakest](#assumptions-and-where-the-model-is-weakest)

---

## The puzzle (Day 6)

Each player splits exactly 100 whole coins across 5 assets. An asset's **ownership** is the coins
the whole room put into it divided by all coins invested. "Above" means strictly above.

| Asset | Pays |
|---|---|
| Candy Bonds | 1.5x, always |
| Reindeer Power | 2x if ownership > 40%, else 1x |
| Toy Factory | 3x, but 0.5x if ownership > 25% |
| Snowcoins | 5x, but 0x if ownership > 20% (it "melts") |
| Meltdown Insurance | 0x if Snowcoins hold; if they melt, 4x, or 2x if Insurance ownership > 15% |

Score = 100 × (players you beat + ½ × players you tie) / (n − 1). On Day 6, 470 players took part.

## Quick start

You need a C compiler and `make`. OpenMP is optional: it adds speed, and the numbers stay the same.

```sh
make                 # gcc -O2 -std=c11 -Wall -Wextra -pedantic -fopenmp -o crowdsim crowdsim.c -lm
make single          # same without OpenMP (one thread): gcc -O2 -std=c11 -o crowdsim crowdsim.c -lm
make test            # unit tests

./crowdsim --mode replay                 # recompute Day 6 from the published shares
./crowdsim --mode prior                  # before-the-reveal forecast
./crowdsim --mode calibrate --save days/day06_posterior.txt
./crowdsim --mode optimise               # best allocation against the prior crowd
./crowdsim --mode optimise --posterior days/day06_posterior.txt   # ... against the calibrated crowd
./crowdsim --mode sensitivity            # all-in share 5/10/20%, AI share 40/60/80%
./crowdsim --mode prior --portfolio 53/0/42/0/5 --portfolio 0/0/30/0/70   # score any portfolios
```

On macOS, Apple's clang has no OpenMP, so use `make OMP=` (one thread) or install `libomp`.
Sample output of every mode is committed in [`results/`](results/).

## What it found on Day 6

All numbers below come from the files in `results/` (seed 20261206).

### 1. Replay: the published numbers check out exactly ([`results/replay.txt`](results/replay.txt))

From the published shares 21.4 / 6.1 / 25.9 / 20.6 / 25.9, Snowcoins melted (20.6% > 20%), Toy
overflowed (25.9% > 25%) and Insurance was crowded (25.9% > 15%). The multipliers paid were
**1.5 / 1 / 0.5 / 0 / 2**.

- `53/0/42/0/5` = **110.5** coins and `0/0/0/0/100` = **200** coins, both exact.
- 200 is also the most *any* allocation could make in that regime.
- Rank 190 of 470 with 59.5 points decodes uniquely: **189 players above you, 2 tied with you at
  110.5, and 278 below.** Two answers in the "iterated between AIs" list, `64/0/25/10/1` and
  `66/0/23/11/0`, also come out at exactly 110.5.

### 2. Before the reveal: two coin flips ([`results/prior.txt`](results/prior.txt))

| Cliff | P(crossed) |
|---|---|
| Snowcoins > 20% (melt) | 0.538 ± 0.008 |
| Toy > 25% | 0.426 ± 0.008 |
| Insurance > 15% | 1.000 |
| Reindeer > 40% | 0 (none in 4,000 rooms; below 0.0008 at 95%) |

The median Snowcoin share was 20.2% against a 20% cliff, and the median Toy share 24.5% against
25%. Both were coin flips. **The regime that actually happened (melt + Toy over + Insurance
crowded) had a prior probability of 0.177. That made it the least likely of the four regimes that
mattered.** Under the prior, your plan scored 57.6 on average. The ex-post winner `0/0/0/0/100`
scored only 46.8, because it is worth nothing unless Snowcoins melt.

Treat 0.177 as "under this crowd model", not as a fact about the day. Its Monte Carlo error is
±0.006, but reasonable changes to the crowd model move it between 0.134 and 0.203 (see
sensitivity below). The model choice matters far more than the simulation noise.

### 3. Searching everything ([`results/optimise.txt`](results/optimise.txt))

The optimiser scores all 316,251 splits in steps of 2 coins on 1,500 search rooms, refines around
the best at step 1, and hill-climbs. Then it uses **three independent sets of rooms**: the search
rooms find candidates, 4,000 *selection* rooms rank them and pick the winners, and 4,000 *report*
rooms give every number shown. Quoting a winner's score on the same rooms that picked it would
flatter it.

| | Allocation | Mean | p10 | What it bets on |
|---|---|---|---|---|
| best mean | `0/0/67/33/0` | 72.5 | 4.9 | any regime **except** melt + Toy over (where it scores 5) |
| in between | `28/0/48/24/0` | 70.0 | 14.9 | |
| in between | `58/0/30/12/0` | 64.1 | 47.9 | |
| best p10 | `62/0/26/11/1` | 62.2 | 56.1 | nothing in particular: robust |
| your plan | `53/0/42/0/5` | 58.5 | 23.0 | |

**The trade-off is a continuous frontier, not a choice between two extremes.** The optimiser
re-scores every portfolio within 2 points of the search-room frontier (3,258 of them) on the
selection rooms, and prints the exact frontier there: **51 portfolios**, none of which any other
evaluated portfolio beats on both mean and p10. A brute-force check that re-scores all 317,484
evaluated portfolios finds the same 51. For example, `28/0/48/24/0` gives up 2.5 points of mean
for 10 points of p10, and `58/0/30/12/0` is a middle ground the first version missed because it
built the frontier from a top-15 shortlist.

Two paired comparisons, on the same rooms so most of the noise cancels:
- the best-mean plan beats your plan by **+14.0 points (paired se 0.7)**, and the best-p10 plan by
  +3.6 (se 0.4);
- #1 vs #2 by mean (`0/0/67/33/0` vs `0/0/68/32/0`) is +0.13 (se 0.015). That's real but
  negligible, so the exact split near the top doesn't matter.

The robust plan would not have rescued Day 6: in the regime that happened it pays 108 coins,
slightly below your 110.5. Only a bet on melt + Toy over would have.

### 4. Calibration: which crowds could have produced Day 6? ([`results/calibrate.txt`](results/calibrate.txt))

Rejection ABC drew 400,000 crowd mixes. **639 were accepted (0.16%): about 1 simulated room in 626
looks like the real one.** The posterior moved the "random" group from 12.5% to 18.6%, because
random players were the only way to reach 6.1% Reindeer, and the AI group from 55% to 51%.
Optimising against the accepted crowds ([`results/optimise_posterior.txt`](results/optimise_posterior.txt))
gives `0/0/31/0/69` as the best mean (71.8). That is almost exactly the `0/0/30/0/70` that four real
players sent. Against that crowd, 100 Insurance scores 69.6 and your plan 61.3. The frontier also
shows `80/0/20/0/0` at a mean of 70.2 with a p10 of 36, against 6 for the best-mean plan: almost the
same average with a far better bad day.

The posterior predictive checks are where the model is honest about itself:

- 100 Insurance is the top value in 100% of accepted rooms (the spec asked for "at or near the
  top"). **This is not an independent check.** Calibration requires the real regime, and in that
  regime Insurance's 2x is the highest multiplier, so 100 Insurance tops the room by construction.
  The informative checks are the next two, which calibration does not target by default.
- **The model's crowd is too uniform in two ways.** A 110.5-coin plan ranks 152nd in accepted
  rooms (90% interval 129–175), but 190th in reality. The model's most common non-listed answer is
  sent by about 23 players; in reality, by at most 4. Real answers were more varied than the
  model produces, and their values were more spread out. These data don't say *why*: AI answers
  being edited more than the model assumes, human strategies missing from the archetype table,
  and herding would all produce the same pattern. `--abc-rank 1` makes your rank part of
  the calibration target: 99 of the 400,000 draws are accepted instead of 639, and those rooms rank
  a 110.5-coin plan 172nd (167–186).

### 5. Sensitivity ([`results/sensitivity.txt`](results/sensitivity.txt))

"real" is P(the regime that actually happened). The `conc` rows keep the same average crowd but
scale how much it varies from room to room; "fixed mix" gives every room the average crowd.

| Scenario | P(melt) | P(Toy > 25%) | real | Best by mean | Best by p10 |
|---|---|---|---|---|---|
| baseline | 0.53 | 0.42 | 0.177 | `0/0/67/33/0` | `62/0/26/11/1` |
| all-in 5% | 0.40 | 0.46 | 0.134 | `0/0/62/38/0` | `62/0/25/12/1` |
| all-in 20% | 0.64 | 0.38 | 0.191 | `0/0/72/28/0` | `62/0/26/11/1` |
| AI 40% | 0.65 | 0.32 | 0.173 | `0/0/72/28/0` | `61/0/27/11/1` |
| AI 80% | 0.33 | 0.58 | 0.144 | `0/0/62/38/0` | `63/0/24/12/1` |
| conc ×¼ | 0.51 | 0.41 | 0.172 | `0/0/67/33/0` | `62/0/27/11/0` |
| conc ×4 | 0.58 | 0.41 | 0.181 | `0/0/72/28/0` | `62/0/26/11/1` |
| fixed mix | 0.65 | 0.37 | 0.203 | `0/0/73/27/0` | `62/0/26/11/1` |

The gamble shifts its Toy/Snow mix as the melt probability moves; the robust answer barely moves.
A cliff counts as a **coin flip** when it is crossed in 20–80% of rooms. Being near the threshold
isn't enough, because a crowd that always sits at 26% against a 25% cliff is near it but certain.
By that rule, melt and the Toy cliff are coin flips in every scenario.

## How it works

```mermaid
flowchart LR
  CFG["day06.cfg<br/>[game] [crowd] [observed]"] --> GAME["GAME<br/>cliffs -> 2^F regimes<br/>multiplier table"]
  CFG --> CROWD["CROWD<br/>archetypes +<br/>two-level Dirichlet prior"]
  CROWD --> ROOMS["ROOMS<br/>simulate n-1 others;<br/>which cliffs can YOUR<br/>coins still flip?"]
  GAME --> ROOMS
  ROOMS --> SCORE["SCORING<br/>sorted values -><br/>rank by binary search /<br/>lookup table"]
  SCORE --> PRIOR[prior]
  SCORE --> OPT["optimise<br/>coarse grid -> refine -><br/>hill-climb -> select -> report"]
  SCORE --> SENS[sensitivity]
  CROWD --> ABC["calibrate<br/>rejection ABC"]
  CFG --> REPLAY[replay]
```

The ideas that make it fast and correct:

- **Exact thresholds.** "Share > 20%" is decided as `10000 × asset_total > 2000 × room_total` in
  integers, so exactly 20.0% does not melt. Values are integers too (coins × multiplier × 10,000),
  which makes ties exact.
- **Regimes.** With F cliffs there are 2^F regimes, and each regime fixes every multiplier.
  `game_finish()` precomputes a `mult[regime][asset]` table, and the rule language ("the last
  matching rule wins") is evaluated once, not per player.
- **Your coins move the room.** You are one of the 470, and your 100 coins can tip a cliff that the
  other 469 left within 100 coins of it. Each room records which cliffs are still *switchable* and
  at what coin count. It stores the others' sorted values for each reachable regime, so a
  portfolio's score is: pick the regime from your coins, compute your value, count who is below.
- **Common random numbers.** Every portfolio faces the same simulated rooms, so comparing
  portfolios is not swamped by sampling noise. Each room has its own random stream, seeded from
  `(seed, stream, room)`, so results are identical with any thread count.
- **Three sets of rooms against the winner's curse.** Candidates are found on search rooms,
  winners are picked on selection rooms, and every printed number comes from a third, untouched set
  of report rooms. Close calls get a paired standard error.

The full walkthrough, section by section with the maths and the design choices, is in
[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

## Using it for a new day

Copy `days/day06.cfg`, change the `[game]` rules, paste the AIs' answers into `[crowd]` as
`ai <name> <allocation>` lines, and run `prior`, `optimise` and `sensitivity`. After the reveal,
fill `[observed]` and run `replay` and `calibrate`. [`docs/NEW_DAY.md`](docs/NEW_DAY.md) walks
through it with a checklist. [`days/example_lighthouse.cfg`](days/example_lighthouse.cfg) is an
invented four-asset game with a low-side cliff ("pays only if under 10% join") and a cross-asset
rule. It shows that nothing in the engine is Day-6 specific.

## Command line

```
crowdsim [--mode replay|prior|calibrate|optimise|sensitivity|test] [options]

  --config FILE          game + crowd + observed (default: the built-in Day 6 config)
  --rooms R              simulated rooms (default: prior 4000, optimise 1500, sensitivity 1000)
  --n N                  players per room (default: from the config)
  --seed S               random seed (default 20261206)
  --step K               coarse grid step for optimise / sensitivity (default 2)
  --portfolio C/R/T/S/I  portfolio to report in prior mode (repeatable)
  --scoring rank|value|relative
  --top K                rows in the top-K tables (default 15)
  --centres K            refine around the top K of the coarse pass (default 30)
  --val-rooms R          selection rooms and report rooms for optimise (default 4000 each)
  --abc-draws D          crowd mixes drawn by calibrate (default 400000)
  --abc-tol X            share tolerance in points (default 1.5)
  --abc-regime 0|1       also require the observed regime (default 1)
  --abc-dupes 0|1        also require no unlisted answer above others_max + 2 (default 0)
  --abc-rank 0|1         also require your value to rank within n/20 of your real rank (default 0)
  --save FILE            calibrate: write the accepted crowd mixes
  --posterior FILE       prior / optimise: draw crowds from saved accepted mixes
  --allin-share X        override the all-in group's prior mean share
  --ai-share X           override the AI group's prior mean share
  --threads T            OpenMP threads (default: all cores)
  --dump-config          print the built-in Day 6 config and exit
```

**Scoring rules.** `rank` is the contest's rule (ties count half). `value` is your final value in
coins. `relative` maps the worst value to 0, the median to 50 and the best to 100, linearly in
between.

## Project layout

```
crowdsim.c                  the whole simulator (one file, C11, libc + libm, OpenMP optional)
Makefile                    build, test, regenerate samples, check the config file
days/day06.cfg              Day 6: rules, crowd archetypes, observed results (= --dump-config)
days/day06_posterior.txt    639 crowd mixes accepted by calibrate (input for --posterior)
days/example_lighthouse.cfg an invented game showing the config language
results/*.txt               sample output of every mode
docs/HOW_IT_WORKS.md        code walkthrough: design, maths, trade-offs
docs/NEW_DAY.md             how to set up a new day
.github/workflows/ci.yml    build with -Werror, tests, replay, determinism check, smoke runs
```

`crowdsim.c` reads top to bottom in 11 numbered sections: basics, RNG, game, crowd, config, rooms,
scoring, reporting, modes, tests, main. Search for `=== 6 ROOMS` and so on to jump between them.

## Tests and reproducibility

`./crowdsim --mode test` runs 48 checks ([`results/test.txt`](results/test.txt)), including:

- the replay values: `53/0/42/0/5` = 110.5 and `0/0/0/0/100` = 200, exactly;
- 20.0% does **not** melt Snowcoins (nor 25.0% overflow Toy, 15.0% crowd Insurance, 40.0% double
  Reindeer);
- ties count half, including an 18-way tie at the top (98.19 points);
- rank 190 of 470 with 59.5 points means exactly 2 ties;
- xoshiro256** reference outputs, Gamma/Dirichlet sampler means, rounding that always sums to 100;
- every split counted: 10,626 at step 5, 316,251 at step 2, 4,598,126 at step 1;
- your 51st Snowcoin melts a room where the others hold 9,350;
- the lookup table agrees with binary search on all 1,001 possible values;
- the reallocation check flags 53 Candy when 95% of rooms melt with Insurance > 15%, and does
  **not** recommend a move that tips a cliff against you (the 30 → 4 case);
- the reallocation check also ignores a move that wins in 95% of rooms but lowers the average;
- the frontier keeps exactly the non-dominated points (and the near-frontier keeps near-misses),
  and a coin flip means crossed in 20–80% of rooms.

The CI workflow builds with `-Werror`, runs the tests and the replay, checks that
`days/day06.cfg` matches the built-in config, and confirms that the one-thread and OpenMP builds
print identical numbers.

## Assumptions, and where the model is weakest

In plain language:

1. **The crowd is a mix of named types.** These are AI answers (copied or tweaked), all-in
   players, a few hand-made human styles, and random players. A player type that isn't in the
   table cannot appear. On Day 6, 4 players sent `0/0/30/0/70`, which the model essentially never
   produces.
2. **Uncertainty about the crowd is a two-level Dirichlet.** How much of the room each group makes
   up, and which answers inside each group are popular, vary from room to room. How *much* they
   vary is set by two concentration numbers that are judgement calls (`conc_groups 40`,
   `conc_within 20`). The forecast probabilities depend on them.
3. **Players act independently** given the room's mix. Real rooms have herding: a group-chat tip or a
   viral AI answer moves many players at once. The Dirichlet room-to-room variation is the only
   stand-in for this.
4. **Copying and tweaking are simplified.** A player either copies an answer exactly or adds
   Gaussian noise (sd 6 coins) to its non-zero entries. The calibration shows this is too tidy.
   The model makes too many identical answers (about 23 vs at most 4 in reality) and its values
   are too bunched up (a 110.5-coin plan ranks about 152nd, not 190th). Which part of the model is
   wrong (how much people edit AI answers, which human strategies are missing, or herding) isn't
   identified by these data. **This is the weakest part of the model.**
5. **The prior is set by hand.** The group shares (55% AI, 12.5% all-in, 20% human, 12.5% random)
   and the all-in split are judgement calls, not fitted to Day 6's shares. The all-in default
   follows the brief's 10–15%, which itself drew on Day 6's 48 all-in players. The sensitivity mode
   exists because the answer to "what's best" moves with these numbers.
6. **The ABC tolerances are choices** (shares ±1.5 points, counts within 2√k + 2). Tighter means
   fewer accepted mixes and noisier summaries; looser means a vaguer posterior. Rejection ABC is
   also only as good as the summaries it matches. Shares and a few counts can't see the spread of
   values, which is why the rank check fails unless you add `--abc-rank 1`.
7. **Mean vs bad-day score is your call.** The tool shows both and the Pareto front, but which one
   to play depends on what you need from the day (for example, protecting a lead versus catching
   up).
8. **By default the optimiser is exhaustive only at step 2.** It refines at step 1 around the 30
   best by mean and the 30 best by p10, then hill-climbs from the top 5 of each. A step-1 optimum
   far from every good step-2 point would be missed. On Day 6 that didn't happen: `--step 1`
   searches all 4,598,126 splits (73 s on 2 cores) and finds exactly the same top 3 by mean and by
   p10 as the 6-second default.
9. **Monte Carlo error is the small error.** Every probability has a standard error, and close
   calls get a paired one (`0/0/67/33/0` beats `0/0/68/32/0` by 0.13 ± 0.015: real, but
   negligible). The bigger uncertainty is the crowd model itself, which moves P(the real outcome)
   between 0.13 and 0.20.
10. **It was judged after the fact.** Every Day 6 number here was produced after the reveal. The
    honest test is prospective: before the next comparable day, write down the decision rule
    (e.g. "play the frontier point with p10 ≥ 40 and the best mean"), save the `prior` output with
    its date, and compare it afterwards with a simple baseline, such as equal odds on every regime.

## Changes after an independent review

The first public version was audited by an independent review, which reproduced the tests and the
headline numbers and then found real problems. All are fixed, and the numbers above reflect the
fixes:

| Finding | Fix |
|---|---|
| The Pareto front was built from a top-15 shortlist, hiding 45 of 51 non-dominated allocations; the README claimed a "gap" between gamble and hedge | The frontier is computed over **every** evaluated portfolio, then re-scored; the claim is withdrawn |
| The "fresh" rooms both picked the winners and reported their scores | Three independent room sets (search, selection, report) and paired standard errors for close calls |
| Monte Carlo errors were presented as if they were the uncertainty | Sensitivity now varies the crowd's room-to-room variation too, and reports P(real regime) per scenario |
| "100 Insurance is on top" was presented as a check, but follows from the acceptance rule | Labelled as implied, not independent |
| The reallocation warning froze your coins, so it could recommend a move that crossed a cliff (payout 30 → 4) | The check now makes the move in every room and re-scores it |
| The prior regime table mixed all-crowd regimes with portfolio regimes and could omit one | Columns are every regime that occurs for any portfolio, labelled clearly |
| Replay compared an average in coins with a share in %, and failed a valid winner because an unsubmitted plan could pay more | Averages converted to %; the "could anything pay more" line is now information, not a check |
| "Coin flip" was decided by distance, so a certain outcome (P = 1.000) could be called one | A coin flip now means crossed in 20–80% of rooms |

A second review of the fixed version confirmed those fixes and raised three more points, also fixed:

| Finding | Fix |
|---|---|
| The printed frontier was the frontier *of the finalists*, missing 14 of 51 non-dominated allocations on the selection rooms | Every portfolio within 2 points of the search-room frontier is re-scored on the selection rooms; the printed frontier now matches a brute-force re-score of all 317,484 (51 of 51) |
| The reallocation warning counted how often a move wins, not by how much: it recommended a move that won in 95% of rooms but lowered the average payout from 10.0 to 9.6 | A move must win in ≥ 90% of rooms **and** raise the average score; the average change is printed |
| The README attributed the calibration miss to how players edited AI answers | Reworded: the data show the model makes too many identical answers, but not which cause is responsible |


## License

MIT, see [`LICENSE`](LICENSE).
