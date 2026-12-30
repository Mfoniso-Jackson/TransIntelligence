# Experiment 42: published rivals, in their authors' own code

> **Correction (experiment 45).** Our rebuild of DAL used too strict a detector. With the setting its authors state, "better than DAL" on routes is withdrawn (-25%, p = .07; "not worse" holds),
> and the hindsight lead in domains is 11%, not 40%. The text below is as first written.

**In one line.** Our manager beat two published methods in both arenas as
planned. On real routes that lead depended on how the rivals were tuned, and the
encouraging result of experiment 38 was **not repeated**: plain LinUCB is level with ours.

## Hypothesis

Committed (`3298fc6`) before any of the new route data was looked at:

| | hypothesis | outcome |
|---|---|---|
| H1 | routes: `robust` is not worse than GLR-klUCB, nor than DAL | **holds**, but see "Hindsight" |
| H2 | routes: nor than each of three LinUCB variants (repeats experiment 38) | **fails**: inconclusive for two |
| H3 | domains: `doubting` is better than GLR-klUCB and DAL | **holds** |
| H4 | domains: it is better than `linucb_away`, the best simple rival in development | **holds** |

## Background

Reviewers would ask for a rival we did not write. Until now every published method
was our own version of it.

- **GLR-klUCB** (Besson et al., JMLR 2022): the author's package SMPyBandits 0.9.7, policy files unmodified.
- **ParetoBandit** (Taberner-Miller, 2026): the author's package, to check experiment 40's rebuild.
- **DAL** (Gerogiannis et al., 2025): we found no public code, so this is **our rebuild** from the paper.

## Methodology

**Part A.** ParetoBandit's own learner on experiment 40's streams, with the same settings as our rebuild.
Used data: this checks the rebuild and nothing else.

**Part B, routes.** Central Canada, Frankfurt, North California and Tokyo, drawn at random from regions never
used as ends. Experiment 38's protocol: ten days choose six routes per pair, the next ninety (18 blocks of five days) are the test.

**Part C, domains.** Nine kinds of change, 60 new seeds, 5000 steps, state held at zero, because these rivals use none.

Each newcomer was tuned on development data and has the setting that did best there for each arena. The first grid was too
narrow for them and was widened. Ours has its two recommended settings, unchanged.

## Baselines

Discounted LinUCB with two settings, sliding-window LinUCB, a running average, random choice, and two references
that see every option (best single; best in the last hour).

## Variables

Varied: method, pair of regions, kind of change. Same for all: outcomes, blocks, seeds, random warm-up (60 steps).

## Metrics

Routes: mean regret in percent of the best route's latency. Domains: share of random play's regret.
"Not worse": the upper 95% limit of the difference is under 10% of the rival's regret.

## Results

**A. The rebuild was fair.** Author's code 56.23, ours 56.21 points; difference +0.02 [+0.01, +0.03]. Experiment 40 stands.

**B. Routes** (percent of latency)

| method | mean |
|---|---|
| `linucb_long` | **0.227** |
| **ours, `robust`** | **0.232** |
| best single route, in hindsight | 0.258 |
| `linucb_away` | 0.269 |
| DAL as printed | 0.309 |
| DAL, scaled | 0.360 |
| `window_linucb` | 0.398 |
| running average | 0.409 |
| ours, `doubting` | 0.552 |
| GLR-klUCB | 0.909 |
| best in the last hour, sees every route | 0.105 |

**C. Domains** (share of random play's regret, mean of nine kinds)

| ours `robust` | ours `doubting` | `window_linucb` | `linucb_away` | DAL | GLR-klUCB | `linucb_long` | DAL as printed | average |
|---|---|---|---|---|---|---|---|---|
| **6.3%** | **7.1%** | 9.6% | 10.3% | 11.7% | 13.1% | 15.6% | 16.4% | 22.7% |

## Statistical analysis

Paired by block or seed, bootstrap 95% intervals, permutation tests, Holm over the eight planned lines.

| comparison | difference | |
|---|---|---|
| H1 `robust` - GLR-klUCB | -74.5% [-118.7, -38.0] | better |
| H1 `robust` - DAL | -35.6% [-55.4, -20.2] | better |
| H2 `robust` - `linucb_away` | -13.7% [-56.6, +39.5] | inconclusive |
| H2 `robust` - `linucb_long` | +2.5% [-36.9, +58.8] | inconclusive |
| H2 `robust` - `window_linucb` | -41.7% [-78.8, -2.5] | not worse, p = .14 |
| H3 `doubting` - GLR-klUCB | -46.3% [-51.6, -41.0] | better |
| H3 `doubting` - DAL | -39.9% [-45.6, -34.3] | better |
| H4 `doubting` - `linucb_away` | -31.4% [-38.8, -24.0] | better |

`doubting` was also better than both published rivals in each of the four kinds tested singly: swaps, outages, right-or-wrong
outcomes, and `still`, where nothing changes. On domains `robust` did better than `doubting` (by 11%), as in development.

### Hindsight (afterwards)

Each rival with its best setting *on the test data* (`hindsight.py`), which is unfair to ours:

| | GLR-klUCB | DAL | LinUCB |
|---|---|---|---|
| routes | -13.1% [-42.9, +30.6] | -4.2% [-28.8, +25.5] | +15.9% [-30.1, +81.2] |
| domains | -45.2% [-50.9, -39.4] | -39.9% [-45.6, -34.3] | -16.8% [-23.3, -10.1] |

*Corrected.* The domain row first used raw regret instead of this experiment's score, as an automated review noticed:
-46.0% [-52.7, -39.3], -42.7% [-49.3, -36.4], -15.6% [-23.8, -7.8] (`output/hindsight.txt`). The right score (`hindsight_shares.py`) changes no conclusion.

On routes nothing separates the good methods. H1's margins there are mostly about tuning. For GLR-klUCB, our mapping of
outcomes to [0, 1] is part of it: six routes of very different length share one scale, and the Gaussian version, scaled to the noise, did far better.
On domains our lead survives.

### Where ours lost (afterwards)

One block of one pair (Central to Tokyo, block 9) accounts for 0.057 of `robust`'s 0.232 (`locked_out.py`). The direct route was slow for a few
minutes right after the warm-up, 230 to 250 ms instead of 154. Our method moved to the route by way of Oregon, 164 ms, and **never tried the direct one
again in five days**, though it retried worse routes nine times. A real defect: a retry is valued by its next 60 choices, and what a glitch taught is doubted too slowly.
`doubting` came back after about 2000 steps. Leaving the block out would favour ours and is not a result.

*Later:* experiment 43 fixes the lock-out found here; with the fix the manager leads on new routes.

## Limitations

- DAL is our rebuild. As printed, its exploration rate means one round of forced tries in more steps than our tests
  have, so it never restarts; the scaled version is its idea with our numbers. Tuned for links, that also never restarted.
- GLR-klUCB needed choices the paper leaves open: scale, confidence, exploration rate (`rivals.py`).
- Not fully independent of experiment 38: same provider and dates, and some links were seen in the other direction. Eighteen blocks give wide intervals.
- We designed the domains. Holding the state at zero suits these rivals but is not what ours is for.
- Regret per step was divided by steps less 100, though the warm-up is 60 steps, here and in experiments 37 and 38. All figures are 0.09% (routes)
  to 0.8% (domains) too high in relative terms, equally for every method. Shares and comparisons are unaffected.

## Interpretation

By the rule set beforehand, the paper may say that the manager **holds its own against two published methods for changing conditions**, in these two
arenas, with the hindsight check beside it. And experiment 38 is **not repeated**: its lead of a third over the LinUCB variants, never significant, has shrunk to
none. For repeated choices without context on real links, discounted LinUCB (0.998, 1.0) is as good as ours in what we can measure, and far simpler; we no longer
recommend `robust` over it there. All differences between good methods are under 0.2% of latency.

In simulated domains with real change the lead is large and robust to tuning. That is the pattern of the whole series: our simulators change more than the real
data we could find.

## Future experiments

1. Fix the lock-out: a retry must be worth more when it could pay for days, and one bad spell must not settle the matter. Develop in simulation with glitches at the start.
   Routes from eight of CALM's fifteen regions are now used up as a test.
2. Predictive sampling and a bandit over bandit, the nearest published relatives still not run.
