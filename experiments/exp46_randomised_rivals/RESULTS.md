# Experiment 46: rivals that explore at random

> **Correction, 30 December 2026.** An automated review noticed that each rival replayed one sequence of random draws in every world. With separate draws per world and five
> replicates (`replicates.py`, `output/replicates_*.txt`) no conclusion changes. On routes (43) the hindsight lead is 41%, not 34%; on routes (42) it is 20%, now p = .02. "The gap is closed"
> below holds only for few actions and at most one number of context. The text and tables below are as first written. Full [audit](../../docs/milestone11/experiment46-independent-audit.md).

**In one line.** Randomised versions of discounted LinUCB do not take the lead away. They were mostly no better than the optimistic version we had been using.

## Background
Every linear rival so far explored by optimism. Reading Werge et al. (UAI 2026) in full showed that randomised versions had far less regret in their simulations,
in one case under a third. If that held here, our leads would have been over the weaker kind of rival.

## Hypothesis
Committed with the settings before the test (`run.py`). H1: `floored`, the recommended manager, is better than both randomised rivals in both simulated arenas.
H2: the same on the two network data sets where we claim a lead over LinUCB. Both were expected to hold: in development the randomised versions were no clear improvement.

## Methodology
Two rivals on top of our discounted LinUCB, with the same estimates and standard errors (`rivals.py`): `own` moves each action's estimate by its own random draw (Thompson sampling), `shared`
moves all by one draw. Settings were chosen for each arena on development data of the same kind; ours has one configuration for all.
- **Domains, and domains with a state:** nine generated kinds of change, sixty **new** seeds.
- **Routes (42), routes (43), RIPE Atlas (44):** used before, so they can weaken earlier claims and not make new ones.

## Baselines
Optimistic discounted LinUCB on the same grid, and for each style the best of twenty settings *on the test data*, which is unfair to ours.

## Variables
Varied: style, discount (0.98 to 0.999), spread (0.25 to 2 standard errors). Same for all: outcomes, seeds, warm-up.

## Metrics
Regret in percent of random play (simulation) or of the best route's latency (networks). "Not worse": the upper limit is under 10% of the rival's regret.

## Results
Difference of ours from each rival:

| arena | `own`, tuned beforehand | `shared`, tuned beforehand | better of the two styles, best in hindsight |
|---|---|---|---|
| domains (new seeds) | -21% [-26, -15] | -24% [-31, -17] | -18% [-24, -12] |
| with a state (new seeds) | -22% [-24, -20] | -24% [-26, -21] | -22% [-24, -20] |
| routes (43) | -66% [-102, -31] | -45% [-63, -32] | -34% [-56, -14] |
| RIPE Atlas (44) | -61% [-120, -18] | -75% [-161, -21] | -34% [-48, -20] |
| routes (42) | -41% [-74, -15] | -33% [-52, -15] | -19% [-36, -5], **p = .10** |

- **H1 and H2 hold.** Every difference but the last is significant after correction.
- **Randomising did not help here.** With settings tuned beforehand, the randomised versions were significantly worse than optimism in four of ten comparisons (by 5 to 9% in simulation, by 37% on routes (43))
  and significantly better in none. With hindsight they were slightly ahead of optimism on both sets of AWS routes (0.217 against 0.238, and 0.164 against 0.178; not tested) and behind elsewhere.
- **An earlier number shrinks.** On routes (43) we had given LinUCB its best setting on the test data and found a lead of 49%. This grid is wider and holds a better one (0.999, 2.0): the lead is 40% [11, 71], p = .03.
- On RIPE Atlas the lead over optimistic LinUCB with its best setting is 26% [7, 47], as in experiment 44; p = .08 with this family of lines.

## Statistical analysis
Paired by seed, block or group; bootstrap 95% intervals, permutation tests, Holm over the lines printed together (`output/`).
Added afterwards: RIPE Atlas without its shortest route (0.33 ms), whose percentages are extreme. The leads over both styles grow, and stay significant with hindsight (-49% [-73, -27] and -58% [-88, -32]).

## Limitations
- Three of the five arenas are reused. The manager was built after seeing routes (42), so its numbers there are not a test.
- The rivals follow Kim and Tewari's (2020) idea as described by Werge et al., with our estimated noise level and tuned spread in place of theoretical constants. Werge et al.'s own posterior-based versions were not run.
- Their worlds differ: up to 32 dimensions and many arms. Ours have at most one number of context and few actions, so this does not contradict their result.
- The settings tuned on RIPE Atlas came from 16 pairs and turned out poor on the test. The hindsight column is the fairer one there.
- Not covered: the choice of language models (experiments 39 to 41), where the leads are smaller and a randomised rival could matter.

## Interpretation
The gap we named in the paper's limitations is closed for few actions and little context. It was a fair worry and the answer happens to favour us. What separates ours from these
rivals is not how they explore.

## Future experiments
Randomised rivals for the choice of language models, where the context has six numbers.

## Reproduce
```
PYTHONPATH=. python experiments/exp46_randomised_rivals/calibration.py ATLAS_DIR
PYTHONPATH=. python experiments/exp46_randomised_rivals/run.py domains              # or "with a state"; about 20 minutes each on four cores
PYTHONPATH=. python experiments/exp46_randomised_rivals/run.py atlas ATLAS44_DIR    # routes42 and routes43 with their folders
```
