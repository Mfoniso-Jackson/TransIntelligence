# Experiment 26 results: local changes and costly revisions

Ran: `PYTHONPATH=. python experiments/exp26_local_and_costly_revision/run.py`
(about 2 min on 4 cores). Complete output: `output/main.txt`.

**In short.** When only one action changes, the governor has lower mean
regret than the calibrated reset in all six settings, significantly in
three. Its evidence test, which bought nothing in experiment 21, pays for
itself in the nonlinear environment once revisions cost something. In the
linear one that is inconclusive.

## Hypothesis

Fixed in a commit made before evaluation:

- **H1.** When one action changes, the governor has lower regret than the
  calibrated reset, which forgets the five actions that did not change.
- **H2.** If each revision costs 100, the governor's cost over all
  scenarios is lower than without its evidence test.

## Background

Experiment 21 changed all actions together and made revisions free, and
named both as limitations.

## Methodology

Experiment 21's environment and decision rule, with every outcome
observed. New scenarios flip the sign of one action's effect:
`large_down` (`one_large`), `small_up` (`one_small`), or `large_down`
back and forth every 400 trials (`one_recurring`). Revision costs are
added afterwards. No method knows the price or reacts to it. Nothing was
tuned: settings come from experiments 21 and 24. Seeds 300-319.

## Baselines

The governor without its evidence test; never adapting; a 200-trial
sliding window; the calibrated CUSUM reset; a plain 200-trial challenger.

## Variables

Independent: condition, scenario, environment, revision price (0 or 100).
Controlled: everything else.

## Metrics

Cumulative regret; regret plus price times revisions; experiment 21's
secondary metrics.

## Results

Mean regret, revisions free (linear \| nonlinear):

| | governor | no evidence test | never adapts | window | calibrated reset | plain challenger |
|---|---|---|---|---|---|---|
| one_large | **324 \| 150** | 583 \| 207 | 2061 \| 316 | 1101 \| 382 | 522 \| 198 | 989 \| 300 |
| one_small | 148 \| **102** | 175 \| 157 | **130** \| 243 | 799 \| 263 | 408 \| 161 | 565 \| 229 |
| one_recurring | 1175 \| **192** | **907** \| 204 | 1844 \| 296 | 1833 \| 483 | 1328 \| 431 | 1803 \| 445 |

Regret plus 100 per revision, mean over all seven scenarios:

| | governor | no evidence test | never adapts | window | calibrated reset | plain challenger |
|---|---|---|---|---|---|---|
| linear | **661** | 728 | 3874 | 1617 | 1016 | 3861 |
| nonlinear | **278** | 403 | 714 | 450 | 430 | 2597 |

The windowed learner refits without ever "replacing" a model, so its
continual relearning is not charged.

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted within each family
(30 comparisons for H1, 10 for H2).

- **H1: partly supported.** Significant in linear `one_large` (-198,
  p = .003), linear `one_small` (-259, p = .001) and nonlinear
  `one_recurring` (-239, p = .001). The other three are in the same
  direction but inconclusive.
- **H2: supported in the nonlinear environment** (-124 [-198, -64],
  p = .0002), **inconclusive in the linear one** (-67 [-166, 24],
  p = .19). The test saves 0.6 to 1.0 revisions per run.
- With revisions priced, the governor costs less than the calibrated
  reset in both environments (-355, -152, p = .0002). Most of that is
  regret: the two revise about equally often.

## Limitations

- The price of 100 is arbitrary, and the same for right and wrong
  revisions. A lower price weakens H2: with free revisions, dropping the
  evidence test costs almost nothing in the linear environment (4).
- Two actions were tried as the changed one, with one size of change.
- The mean over scenarios weights them equally, which is a choice.
- Mild change and high noise, where the governor lost before, are not in
  this set.
- Changing one action leaves less evidence: in the nonlinear environment
  the governor took about 145 trials to replace its model for `large_down`.

## Interpretation

Not forgetting is worth most when most of what is known is still true.
The governor's model of the regime before the change keeps answering for
actions its replacement has not yet learned, while a reset must relearn
all six. The evidence test is insurance, worth its premium only where a
revision has a price. In the linear environment with a recurring change,
dropping it even had the lower mean regret (not significant).

## Future experiments

- Revise one action's model at a time instead of the whole model.
- Tell the governor the price of a revision, and set its evidence
  threshold from it.
