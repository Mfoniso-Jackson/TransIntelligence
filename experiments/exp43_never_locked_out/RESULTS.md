# Experiment 43: an option left in a bad spell is found again

> **Correction (experiment 45).** Our rebuild of DAL used too strict a detector. With the setting its authors state, the hindsight lead over DAL is 34%, not 40%, and still significant. The text below is as first written.

**In one line:** two small retry rules cure the lock-out found in experiment 42, and with them the manager had 62 to 70%
less regret than three discounted LinUCBs on new real routes. That is the first significant lead over every simple rival we
named on real data. It is worth about 0.2% of latency.

## Hypothesis
Stated before any look at the test routes (commit `9904ed0`, `run.py`):
H1, on real routes the repaired manager (`floored`) beats the manager as it was (`doubting`). H2, on generated domains it is not
worse. H3, on simulated routes with a slow spell near the start it beats `doubting` and three LinUCBs. H4, on real routes it is
not worse than each of the three LinUCBs.

## Background
In experiment 42 one route was slow for a few minutes near the start. The manager left it and did not try it again in five
days. Doubt about an unchecked answer grows in units of the noise, so where noise is tiny beside the gaps between options it
never gets large enough, and a retry was valued only by its next few choices.

## Methodology
`BoundedRechecks` wraps any investigator and adds two rules.
1. **Look again soon after a bad surprise.** If the option believed best does worse than expected by over three standard
   deviations, it is tried again after 30 steps, then 60, 120 and so on, until it is as good as it used to be.
2. **A floor.** Every option is retried once `budget × time since its last try` reaches its believed gap to the best. The
   cost is about `budget` per step and option.

If a retry does better than the best was believed to, it is followed up at once. The second rule is a form of forced exploration (Lai and
Robbins 1985); the first resembles the back-off used in networking. Neither is claimed as new.

The rule and its settings were developed on simulations only (`output/calibration.txt`). The floor alone helped little. A first
version of the early look reacted to any loss of first place and cost 8 to 20% on the domains, so it was limited to
surprises. Budget 0.0003 and first look 30 were then frozen, the same for all tests.

**Test data.** Routes between Ireland, Mumbai, North Virginia and Oregon, drawn at random from the seven CALM regions never used
as ends: six pairs, 18 blocks of five days, at most six routes each, experiment 38's protocol. Domains: ten kinds of change, 40 new seeds.
Simulated early spells: 40 new seeds.

## Baselines
The manager before the repair, with and without the outlier cap (`robust`, `doubting`); discounted LinUCB with discounts 0.99, 0.995 and
0.998; random play. For reference: the best single route in hindsight, and last hour's best, which needs every route measured.

## Variables
Independent: method, arena. Controlled: data, seeds, warm-up, order of play. Known to all: which direction is better, the options.

## Metrics
Routes: regret in percent of the best route's latency, averaged over pairs per block. Simulations: share of random play's regret.

## Results

| | real routes, % of latency | worst block | ten domains | early spell |
|---|---|---|---|---|
| **`floored`** | **0.144** | 0.27 | 8.2% | 2.4% |
| `robust` with the repair | 0.121 | 0.22 | 9.3% | 2.9% |
| `robust` | 0.235 | 0.88 | | |
| `doubting` | 0.273 | 0.62 | 8.0% | 5.2% |
| LinUCB 0.998 | 0.374 | 1.73 | 15.6% | 6.8% |
| LinUCB 0.995 | 0.445 | 1.24 | 11.7% | 5.1% |
| LinUCB 0.99 | 0.477 | 1.71 | 10.5% | 5.2% |
| best single route in hindsight | 0.203 | 0.54 | | |
| last hour's best (measures all) | 0.108 | 0.28 | | |

## Statistical analysis
Paired by block or seed, bootstrap 95% intervals, permutation tests, Holm over the nine lines.

| | difference | p | |
|---|---|---|---|
| H1 routes, against `doubting` | -47% [-64, -31] | .0002 | **holds** |
| H2 domains, against `doubting` | +1.9% [-1.4, +5.1] | .27 | **holds** (not worse) |
| H3 early spell, against `doubting` | -53% [-88, -27] | .0002 | **holds** |
| H3 against LinUCB 0.99, 0.995, 0.998 | -53%, -52%, -64% | .0002 | **holds** |
| H4 routes, against LinUCB 0.99 | -70% [-112, -36] | .0002 | **holds**, better |
| H4 against LinUCB 0.995 | -68% [-104, -34] | .0004 | **holds**, better |
| H4 against LinUCB 0.998 | -62% [-112, -21] | .005 | **holds**, better |

**Checks made afterwards** (`checks.py`):
- *Rivals tuned on the test data itself.* The lead remains over the best of twelve LinUCBs (0.281, -49% [-79, -22]), the better of two DAL settings
  (0.239, -40% [-53, -27]), one sliding-window LinUCB (-68%), and the best of twelve "probe now and then, use the best recent median" rules (-83%).
- *The routes of experiments 38 and 42.* There the manager has less regret than the same three LinUCBs: by 64 to 67% on the first set
  and 33 to 50% on the second, all significant. These are not fresh: the second set revealed the defect.

**By the rule set beforehand**, `floored` becomes the recommended manager, and is recommended over LinUCB for repeated choices like these routes.

## Limitations
- **The stakes are small.** Against the best LinUCB named beforehand the gain is 0.23% of latency, about 0.3 ms on 134 ms.
- One provider, the same three months as experiments 38 and 42, and some of the links were read there in the other direction. Eighteen blocks.
- This was the third set of routes. The first two gave no significant lead; the method was changed after each. The correction covers this experiment only.
- The best variant on these routes was `robust` with the repair, significantly ahead of `floored` (by about a sixth). Development had pointed the other way.
- On Ireland to North Virginia, where the direct route is nearly always best, every LinUCB did better (0.002 to 0.004 against 0.020).
- Where all options can be measured at once, last hour's best is still better than any learner.
- The best single route is known only in hindsight, so -29% against it says that routes really change, not that anyone could have used it.
- `rechecks.py` was tested without a state on the routes and with one in the domains, not inside the full agent, nor on right-or-wrong outcomes from language models.

## Interpretation
The defect was not rare: the repair halved regret on routes chosen before anyone looked at them. Experiment 42's
verdict, that no good method stands out on real routes, held for the manager as it was and not as it is now. The lead comes from
finding a former best again soon after a passing bad spell. That is something these data reward, and data without such spells would not.

## Future experiments
Data from another provider or another kind of system, with this version frozen. Paris, Seoul and Sydney are the last unused CALM regions. The repair inside
the full agent, and on right-or-wrong outcomes.

## Reproduce
```
PYTHONPATH=. python experiments/exp43_never_locked_out/calibration.py
PYTHONPATH=. python experiments/exp43_never_locked_out/run.py REGIONS_DIR        # 37 minutes on four cores
PYTHONPATH=. python experiments/exp43_never_locked_out/checks.py new REGIONS_DIR
```
