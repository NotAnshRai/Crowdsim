# Setting up a new day

A day is one text file in `days/`. Start from the Day 6 file:

```sh
cp days/day06.cfg days/day07.cfg
```

The file has three sections. You edit `[game]` once, when the puzzle is posted. You edit `[crowd]`
every night as AI answers come in. You fill in `[observed]` after the reveal.

## The night before: `[game]` and `[crowd]`

### 1. Write down the rules (`[game]`)

```
[game]
name     Day 7 - Whatever It Is
coins    100          # coins each player splits (whole coins)
players  500          # your best guess of the room size
scoring  rank         # rank | value | relative

asset  Gold    1.2    # asset <name> <base multiplier>
asset  Rocket  4
asset  Hedge   0

label  rocket_crowd = Rocket > 30          # optional short name for a cliff, used in reports

rule   Rocket = 0.5  if Rocket > 30        # rule <asset> = <multiplier> if <conditions>
rule   Hedge  = 3    if Rocket > 30
rule   Hedge  = 1.5  if Rocket > 30 and Hedge > 20
```

- A **condition** is `<asset> <op> <percent>`, with `op` one of `>`, `>=`, `<`, `<=`. Join several
  with `and`. `Toy>25` works too.
- **Rules apply top to bottom, and the last one that matches wins.** Put the general case first
  and the special case after it, as the two Hedge rules show.
- **Thresholds are exact.** `> 20` is false at exactly 20.0%.
- Multipliers may have up to 4 decimals and percentages up to 2.
- Asset names are case-insensitive, and a unique prefix is enough (`Rock` for `Rocket`).

**Sanity check:** run `./crowdsim --config days/day07.cfg --mode prior --rooms 500`. The regime
table lists every regime that occurred, with its multipliers; read each row and confirm that is
what the puzzle text says.

### 2. Describe the crowd (`[crowd]`)

**Groups** say what share of the room each kind of player makes up *on average*:

```
group  ai      0.55     # copied or tweaked an AI answer
group  allin   0.125    # everything on one asset
group  human   0.20     # hand-made answers
group  random  0.125    # no real plan
conc_groups  40         # how sure you are of those shares (higher = surer)
conc_within  20         # how sure you are which answers inside a group are popular
```

The shares don't need to add up to 1, since they are normalised. With `conc_groups 40`, a 12.5%
group typically varies between about 5% and 22% from room to room. Use 100+ if you're confident,
or 15 if you have no idea.

**AI answers.** Paste one line per answer you collected. Each line becomes an exact copy and a
tweaked copy:

```
ai_weights  1 3      # relative weight: exact copy vs tweaked copy
ai_sd       6        # tweaks: Gaussian noise of this many coins on the non-zero entries
ai  gpt_tonight      30/40/30
ai  gemini_tonight   20/50/30
```

`ai_weights` and `ai_sd` apply to the `ai` lines *below* them. You can change them halfway down
the list if some answers seem more likely to be copied verbatim.

**All-in players.** One weight per asset, in asset order:

```
allin  0.3 0.5 0.2       # Gold, Rocket, Hedge
```

**Anything else:**

```
#     name        group   weight  kind    allocation   param
arch  cautious    human   1       jitter  60/20/20     5      # noise sd 5 coins
arch  gambler     human   1       dirich  5/80/15      15     # fuzzy "mostly Rocket" style
arch  equal       human   0.3     exact   34/33/33
arch  uniform     random  1       random  -            1      # Dirichlet(1,...,1)
```

| kind | meaning | param |
|---|---|---|
| `exact` | this allocation, verbatim | (none) |
| `jitter` | Gaussian noise on the non-zero entries, re-rounded to the coin total | sd in coins (default 5) |
| `dirich` | Dirichlet-multinomial centred on the allocation | concentration: higher = closer (default 20) |
| `random` | Dirichlet(param, …, param), then multinomial | default 1 = uniform over all splits |

Weights are relative *within a group*.

### 3. Run it

```sh
./crowdsim --config days/day07.cfg --mode prior          # what are the regimes and their odds?
./crowdsim --config days/day07.cfg --mode optimise       # best mean / best p10 over every split
./crowdsim --config days/day07.cfg --mode sensitivity    # does the answer survive other crowd mixes?
./crowdsim --config days/day07.cfg --mode prior --portfolio 10/60/30 --portfolio 0/50/50   # your candidates
```

What to look at, in order:

1. **Coin-flip cliffs** (crossed in 20–80% of rooms). If there are any, the day hinges on them,
   and your view of the crowd matters more than anything else.
2. **The Pareto front.** It lists every non-dominated portfolio, usually a continuous range. Pick
   the point whose mean / bad-day trade-off suits your position.
   "#1 vs #2" tells you whether the top of the table is a real difference or noise.
3. **"Regimes it is built for"** for the portfolio you like. Do you believe those regimes are
   likely?
4. **Consistency warnings.** If moving a whole holding into another asset does better in 90%+ of
   rooms *and* on average, that's almost always a mistake.
5. **Sensitivity.** If the winner changes completely between "AI 40%" and "AI 80%", or between
   the `conc` rows, the answer depends on your crowd guess, so look at the robust (p10) column.

If a group must be explored that isn't called `ai` or `allin`, `--ai-share` / `--allin-share`
won't find it. Edit the `group` line instead.

## After the reveal: `[observed]`

Fill in what the site publishes:

```
[observed]
players     500
share       21.4  6.1  25.9  20.6  25.9     # % of all coins per asset, as published
average     21    6    26    21    26       # optional
count       0/0/0/0/100  18                 # the "most common answers" list
count       0/0/0/100/0  17
others_max  4                               # every unlisted answer had at most this many
best        0/0/0/0/100  200  18            # best plan, its value, how many sent it
myplan      53/0/42/0/5
myvalue     110.5
myrank      190
myscore     59.5
```

Then:

```sh
./crowdsim --config days/day07.cfg --mode replay        # exact recomputation + checks
./crowdsim --config days/day07.cfg --mode calibrate --save days/day07_posterior.txt
./crowdsim --config days/day07.cfg --mode optimise --posterior days/day07_posterior.txt
```

- **replay** must say "all checks passed". If your value doesn't match, a rule is wrong.
- **calibrate** prints the accepted group shares. **Carry the posterior group shares forward into
  tomorrow's `group` lines**; that is how the prior gets better each day. Also read the predictive
  checks: if "most common OTHER answer" is far above the real one, lower `ai_weights` for exact
  copies tomorrow.
- If calibrate accepts almost nothing, the prior and the data disagree. Look at which rejection
  reason dominates, and widen `--abc-tol` or rethink the group shares.

## Checklist

- [ ] `replay` (or `prior` before the reveal) regime table matches the puzzle text
- [ ] tonight's AI answers pasted as `ai` lines
- [ ] group shares updated from yesterday's calibration
- [ ] decision rule written down **before** running (e.g. "the frontier point with p10 ≥ 40 and
      the best mean")
- [ ] `optimise` and `sensitivity` run; coin-flip cliffs noted
- [ ] the `prior` output saved with today's date, to compare after the reveal with a simple
      baseline (e.g. equal odds on every regime)
- [ ] the chosen portfolio's "built for" regimes are ones you believe in
- [ ] no consistency warnings, or you know why you're ignoring them
