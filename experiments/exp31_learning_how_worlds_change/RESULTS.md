# Experiment 31 results: learning how a world changes

Ran: `PYTHONPATH=. python experiments/exp31_learning_how_worlds_change/run.py`
(33 min on 4 cores). Complete output: `output/main.txt`.

**In short.** The governor can learn from its own record whether changes
are constant moves. Over long lives it then does about as well as the
better of the two fixed rules in every kind of world, without being told
which. In short lives, with few changes to learn from, the learning costs
9% in the linear environment. By the rule fixed in advance it is therefore
an option (`learn_moves=True`), not the default.

## Hypothesis

Fixed, with the rule for adoption and the seeds, in a commit made before
evaluation. "Not materially worse": upper 95% limit under 10%.

- **H1.** Lower regret than `always_shift` in tilted worlds.
- **H2.** Not materially worse than it in moving worlds.
- **H3.** Not materially worse than either fixed rule in mixed worlds.
- **H4.** Averaged over the three, lower regret than each fixed rule.
- **H5.** Not materially worse than `always_shift` over the 12 earlier
  scenarios.

Adoption required H2 and H5 in both environments, and H4 against
`always_shift` in at least one.

## Background

Experiment 30's governor keeps old data shifted by the observed move. That
helped where changes are constant moves and cost 50% more regret in linear
worlds where they are not.

## Methodology

After a change, the new outcomes are compared with the shifted old data.
The likelihood ratio between "same shape, moved" and "different shape" is
combined with a prior: the share of past changes, over all actions, that
were moves. The posterior decides whether the shifted data are used, and
each change then updates the record once. The prior also weighs the two
kinds of change when looking for the next one. It starts even.

Long worlds have about 40 changes in 8000 trials: all moves, all tilts, or
each with equal chance (new). No numeric setting was tuned. The likelihood
ratio was corrected once during development: with few or noisy outcomes,
the first version could only count against a move.

**A rerun.** Review after the first evaluation found that a change's own
evidence was counted twice when the change was judged again. That was
fixed and everything rerun on the same seeds. No hypothesis changed
verdict; averages moved by under 1%. In mixed linear worlds the advantage
over `never_shift` went from p = .048 to p = .058. The numbers here are
from the rerun; the first run's are in `output/main_before_fix.txt`.

## Baselines

`always_shift` (experiment 30's governor) and `never_shift`.

## Variables

Independent: rule, kind of world, pattern, environment. Controlled:
states, noise and changes per seed.

## Metrics

Cumulative regret; revisions; final belief that a change is a move.

## Results

Mean regret over the four patterns (linear \| nonlinear), 24 seeds:

| world | learns | always shift | never shift | final belief in moves |
|---|---|---|---|---|
| moves | 3018 \| 1326 | 3073 \| 1345 | 4632 \| 2995 | .90 \| .95 |
| mixed | 3736 \| 1991 | 4346 \| 1996 | 4409 \| 2531 | .46 \| .48 |
| tilts | 3220 \| 1748 | 4280 \| 1806 | 3133 \| 1740 | .09 \| .18 |
| **average** | **3325 \| 1688** | 3899 \| 1715 | 4058 \| 2422 | |

Over the 12 earlier scenarios, 30 seeds: 343 against 315 (linear) and 183
against 179 (nonlinear) for `always_shift`; 436 and 279 for `never_shift`.

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted over 62 comparisons
for H1-H4 and over 48 for the single scenarios.

- **H1: linear only.** -25% [-1227, -900], p = .001. Nonlinear: -3%
  [-157, 50], p = 1.0.
- **H2: supported.** Upper limits 1.6% and 3.2%.
- **H3: supported.** The highest upper limit is 4.5%. In the linear
  environment it is better than `always_shift` (-14%, p = .005); against
  `never_shift` the gain is not significant (-15%, p = .058).
- **H4: supported except against `always_shift` in the nonlinear
  environment.** Linear: -15% and -18%; nonlinear against `never_shift`:
  -30% (all p = .001). Nonlinear against `always_shift`: -2% [-81, 26].
- **H5: nonlinear only.** Upper limit 3.0%. Linear: +8.8%, upper limit
  15.7%. It is significantly worse in 4 of 24 scenarios (linear abrupt
  severe, sparse feedback and one recurring; nonlinear high noise) and
  better in 1.

## Limitations

- The 12 earlier scenarios contain only constant moves, so a rule that
  assumes them is as good as told. H5 measures the price of not knowing.
- Two kinds of change are distinguished, and the record is pooled over
  actions and never forgets: a world that switched from one kind to the
  other halfway would be learned slowly.
- The right functional form is given.

## Interpretation

Which bet to make about change can be learned, but only by something that
lives through enough changes. For a long-lived agent in an unknown world,
learning is the safer choice. For a short run where changes are known to be
constant moves, say so.

An even prior is the reason for the cost in short runs. A prior in favour
of moves would lower it, but choosing one from these results would be
fitting the test.

## Future experiments

- A record that forgets, for worlds whose way of changing itself changes.
- Priors carried from one world to the next (Phase 10).
