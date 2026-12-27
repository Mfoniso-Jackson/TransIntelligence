# Experiment 29 results: a self-model learned over a long life

Ran: `PYTHONPATH=. python experiments/exp29_long_lived_self_model/run.py`
(13.5 min on 4 cores). Complete output: `output/main.txt`.

**In short.** Learning a self-model from its own record did not help the
agent, even with about 40 changes to learn from. Nor could it have: told
the exact error of every answer, the same agent did worse. A learner told
what had changed had 73% (linear) and 60% (nonlinear) less regret. What
limits this agent is how slowly it notices and absorbs change, not what
it knows about itself.

## Hypothesis

Fixed, with settings and seeds, in a commit made before evaluation. The
commit says that the calibration seeds pointed against H1 and H2 and for
H3, so this run is a confirmation, not a surprise.

- **H1.** `learned` has lower mean regret than `fixed`, the same
  self-model without a record.
- **H2.** `learned` has lower mean regret than `recheck`, one retry of
  every action after each revision.
- **H3.** `true_errors` does not beat `recheck`, while `told_changes` has
  less than half the regret of the governor alone.

## Background

Experiment 28's self-model had fixed assumptions and few changes to learn
from. This was the fairer test it called for.

## Methodology

8000 trials, a change every 100 to 300. At each change some actions draw a
new effect: all of them, the same two, any one, or one pair in the first
half of the run and another in the second (`handover`). The agent is not
told the pattern. `learned` records at each revision which answers carried
over the previous change had held or failed, by how much, and how long its
models lasted.

Settings (one retry; assumed lifetime 200 for `fixed`, 100 for `learned`)
were chosen on seeds 1000-1011. Evaluation uses seeds 600-615.

## Baselines

The governor alone, `recheck`, `fixed`, and two bounds no real agent could
have: `true_errors` (told every answer's error and the time of the next
change) and `told_changes` (no governor; told which actions changed, it
forgets exactly those and tries each four times).

## Variables

Independent: policy, pattern, environment. Controlled: states, noise and
changes per seed.

## Metrics

Cumulative regret; its share 50 or more trials after a change; retries;
revisions; share of changes answered by a revision before the next one.

## Results

Mean regret (linear \| nonlinear):

| | governor | recheck | fixed | learned | *true_errors* | *told_changes* |
|---|---|---|---|---|---|---|
| all | 30437 \| 9054 | 27919 \| 9391 | 25895 \| 9822 | 27507 \| 8862 | 30916 \| 10053 | 6911 \| 3208 |
| same two | 5010 \| 1149 | 4930 \| 1613 | 5453 \| 1599 | 5403 \| 1860 | 9911 \| 2694 | 2384 \| 1044 |
| any one | 5327 \| 2767 | 5249 \| 2483 | 4828 \| 2304 | 5349 \| 2110 | 5669 \| 3224 | 1213 \| 611 |
| handover | 6532 \| 1904 | 7088 \| 1961 | 6924 \| 2326 | 6263 \| 2857 | 8941 \| 3160 | 2296 \| 1076 |
| **mean** | 11827 \| 3718 | 11297 \| 3862 | 10775 \| 4013 | 11130 \| 3922 | 13859 \| 4783 | 3201 \| 1485 |

The governor answered 63% (linear) and 56% (nonlinear) of changes before
the next came. 59% of its regret fell 50 or more trials after a change,
against 3% and 12% for `told_changes`.

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted over 60 comparisons.

- **H1: not supported.** +355 [-507, 1272] linear, -91 [-363, 175]
  nonlinear; both p = 1.0.
- **H2: not supported.** -166 [-861, 649] and +60 [-185, 302]; both p = 1.0.
- **H3: supported.** `true_errors` is worse than `recheck` (+2563,
  p = .02; +921, p = .046). `told_changes` has 73% and 60% less regret
  than the governor (both p = .002).
- `learned` is significantly worse than the governor alone in two
  nonlinear patterns: same two (+62%, p = .01) and handover (+50%,
  p = .008). It is significantly better in none.

## Limitations

- `true_errors` bounds this decision rule, not every use of
  self-knowledge. The rule assumes that a few retries correct an answer.
  With this governor they often do not, which is why it wastes retries.
- `told_changes` differs from the governor in more than what it is told:
  it keeps a model per action. Its advantage is the value of knowing
  *and* responding at once.
- 16 seeds, and the regret is heavy-tailed. The intervals for H1 and H2
  still allow effects of roughly 5 to 10% either way.
- One mean interval between changes.

## Interpretation

A self-model can only choose among things the agent is able to do. This
governor handles one challenge at a time for its whole model. When changes
come every 200 trials it is often still settling the last one, or has
missed it. Phase 9 is therefore blocked by Phase 8, not by a lack of
self-knowledge, and further self-modelling on this governor is not worth
doing first.

## Future experiments

- Detect and revise per action, so that changes can be handled
  independently and in parallel, with `told_changes` as the target.
- Repeat this experiment if that closes most of the gap.
