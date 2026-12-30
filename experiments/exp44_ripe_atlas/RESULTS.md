# Experiment 44: the lead holds on networks that are not AWS

> **Correction (experiment 45).** Our rebuild of DAL used too strict a detector. With the setting its authors state, the lead over DAL is 26% and not significant (p = .12); "not worse", which H2 claimed, holds.
> The text below is as first written.

**In one line:** on 65 routes between independent servers around the world, the manager, frozen since experiment 43, had 28 to 44% less regret
than six rivals, three of them tuned on this kind of data. All six differences are significant. The gain is 0.2 to 0.5 ms on an average route of 125 ms.

## Hypothesis
Committed before the test data were read (`a2f2315`, `run.py`). H1: `floored` beats the three discounted LinUCBs of experiment 43. H2: it is not
worse than a sliding-window LinUCB, a discounted LinUCB and DAL that were tuned on RIPE Atlas. H3: it beats `doubting`, the manager before the repair.
Expected then: H3 holds, H1 may be inconclusive, **H2 probably fails**, since the tuned window had been ahead in development.

## Background
Experiment 43 gave the first significant lead on real data, from one provider and on the third set of routes tried. It needed a repeat elsewhere with nothing changed.

## Methodology
RIPE Atlas anchors are small servers hosted by independent organisations. Each pings the others every 240 seconds ([screening](../../docs/real-data.md)).
As before, the choice is to go direct or through a third place, six routes per pair are shortlisted on ten days, and learners see one route's delay at a time.

- **Test:** twenty separate groups of eight anchors, never looked at, July and August 2025. Four pairs per group, each anchor an end once, one run of fifty days per pair.
  65 of 80 pairs had enough data by the rule in `data.py`, in 18 groups.
- **Ours:** experiment 43's configuration, chosen in simulation.
- **Rivals:** tuned on twelve other anchors, April to June 2025 (`output/calibration.txt`), or as in experiment 43.

## Baselines
Three LinUCBs as they were; window LinUCB (1000, 2.0), LinUCB (0.998, 2.0) and DAL (4, 10, 0.03), tuned; random play. For reference: the early favourite kept for good, the best single route
in hindsight, and last hour's best, which measures every route.

## Variables
Independent: method. Controlled: data, warm-up, order of play. A step is 240 seconds, not 10, so there are 24 times fewer trials per day.

## Metrics
Regret in percent of the best route's latency, averaged over the pairs of a group. The group is the unit, because pairs in one share relays.

## Results

| | mean of groups | median pair |
|---|---|---|
| **`floored`** | **0.69** | 0.18 |
| `robust` with the repair | 0.71 | 0.15 |
| LinUCB, tuned | 0.96 | 0.25 |
| LinUCB 0.995 | 1.01 | 0.22 |
| LinUCB 0.998 | 1.04 | 0.18 |
| window LinUCB, tuned | 1.08 | 0.28 |
| LinUCB 0.99 | 1.18 | 0.26 |
| DAL, tuned | 1.22 | 0.41 |
| `doubting` | 1.54 | 0.30 |
| early favourite, never changed | 1.62 | 0.19 |
| best single route in hindsight | 1.00 | 0.18 |
| last hour's best (measures all) | 0.58 | 0.07 |

## Statistical analysis
Paired by group, 18 groups, bootstrap 95% intervals, permutation tests, Holm over the seven lines.

| `floored` against | difference | p | |
|---|---|---|---|
| H1 LinUCB 0.99 | -42% [-68, -22] | .001 | **holds** |
| H1 LinUCB 0.995 | -32% [-48, -17] | .005 | **holds** |
| H1 LinUCB 0.998 | -34% [-53, -17] | .005 | **holds** |
| H2 window LinUCB, tuned | -36% [-63, -14] | .014 | **holds**, better |
| H2 LinUCB, tuned | -28% [-47, -11] | .017 | **holds**, better |
| H2 DAL, tuned | -44% [-83, -19] | .001 | **holds**, better |
| H3 `doubting` | -55% [-164, +12] | .33 | **not shown** |

By the rule set beforehand, **the lead holds beyond AWS**.

**Checks made afterwards** (`checks.py`):
- *Rivals tuned on the test itself*, the best of 39 settings: LinUCB -26% [-47, -7], p = .04; window -28% [-51, -10], p = .04; DAL -26% [-51, -2], p = .06, not significant.
- *One pair is 0.3 ms apart* and gives large percentages. Without it the six named differences are -45 to -62%, all significant; against rivals tuned in hindsight they are about -40%,
  p = .09, not significant.
- *In milliseconds* instead of percent: -36 to -58% against the six, all significant.
- *Leaving out any one group* keeps each difference between -25 and -62%.

**Where the lead comes from.**

| | pairs | ahead of LinUCB 0.998 in | ours | LinUCB 0.998 | LinUCB, tuned |
|---|---|---|---|---|---|
| one route nearly always best | 30 | 1 | 0.21 | **0.10** | 0.31 |
| the others | 35 | 26 | **0.42** | 1.14 | 0.87 |

(Regret in %, mean over pairs, without the pair that is 0.3 ms apart.)

## Limitations
- **The gain is small** in absolute terms: 0.40 ms of regret against 0.62 to 0.94 for the named rivals.
- **It is not free.** Where nothing changes, the long-memory LinUCB is better in nearly every pair. On the median pair the methods are level.
- The mean rests on the harder half of the pairs, as it must; 18 groups is not many.
- H3 failed: the repair's own contribution is not shown here. One pair, where `doubting` lost the best route, makes up most of the difference and its uncertainty.
- Latency again, not another kind of decision. Nothing was forwarded: a relayed route is the sum of two pings.
- Fifteen pairs were dropped for missing data, among them all of two groups. The rule was fixed beforehand and is the same for all methods.
- DAL is our rebuild. GLR-klUCB was not run.
- The data may be used for research; commercial use needs the RIPE NCC's permission.

## Interpretation
This is the strongest evidence so far that the method's advantage is real outside our simulators: another operator, other dates, another rhythm, nothing retuned, against rivals that were. We
expected less. It pays where the best option changes, and costs a little where it does not. A user who knows that nothing changes should use the simpler method.

## Future experiments
A different kind of decision, where outcomes are not delays. An ablation of the repair on fresh groups: 393 anchors have not been looked at.

## Reproduce
```
python experiments/exp44_ripe_atlas/fetch.py DIR FIRST LAST 1751328000 60 pairs     # for each group in run.py, 40 minutes in all
PYTHONPATH=. python experiments/exp44_ripe_atlas/run.py DIR                         # 5 minutes on four cores
PYTHONPATH=. python experiments/exp44_ripe_atlas/checks.py DIR
```
