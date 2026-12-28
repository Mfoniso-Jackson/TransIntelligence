# Experiment 32 results: the self-model test on a faster governor

Ran: `PYTHONPATH=. python experiments/exp32_self_model_per_action/run.py`
(30 min on 4 cores). Complete output: `output/main.txt`.

**In short.** A self-model now helps. Over long lives with frequent change
it cut regret by 20% (linear) and 15% (nonlinear) against the governor
alone, and by 25% and 13% against a simple retry rule. In experiment 29 the
same self-model gained nothing; only the governor under it has changed. By
the rule fixed in advance it is adopted for use with `PerActionGovernor`.
Learning from its own record improved on fixed assumptions in one
environment and was worse in the other.

## Hypothesis

Fixed, with the adoption rule and seeds, in a commit made before
evaluation. H1-H4 concern regret averaged over the four patterns.

- **H1.** `learned` beats the governor alone.
- **H2.** `learned` beats `recheck`.
- **H3.** `learned` beats `fixed`, the same self-model without a record.
- **H4.** `true_errors`, the bound with perfect self-knowledge, beats
  `recheck`.
- **H5.** Over the 12 earlier scenarios, `learned` and `fixed` are not
  materially worse than the governor alone (upper limit under 10%).

Adoption required beating both the governor alone and `recheck`, and H5,
in both environments; and `learned` over `fixed` only if H3 held in at
least one.

## Background

In experiment 29 even perfect self-knowledge made the agent worse, because
its governor was slow to turn a retry into a better answer. Experiment 30
replaced that governor.

## Methodology

Experiment 29's worlds, policies and settings, with `PerActionGovernor`
(default settings) in place of `AdaptiveModelGovernor`. The self-model
tracks which answers have not been checked since the last change found and
retries an action when finding out is worth more than it gives up.
`learned` also keeps a record of how often each answer went out of date,
by how much, and how long its models lasted.

Calibration seeds (1000-1002 long, 1000-1007 short) were used to see
whether the test could be won. No setting was changed. Evaluation: seeds
900-923 (long) and 900-929 (short).

**A rerun.** The first run crashed in the sparse-feedback scenario, after
printing the long-life results: an action could be reported before it had
a fitted model. That was fixed and the whole experiment rerun on the same
seeds. The long-life results are identical, line for line.

## Baselines

The governor alone; `recheck` (one retry of every action after each
revision); `fixed`; and the bound `true_errors`.

## Variables

Independent: policy, pattern, environment. Controlled: governor, states,
noise and changes per seed.

## Metrics

Cumulative regret; retries; revisions.

## Results

Mean regret over the four patterns, 8000 trials, about 40 changes:

| | governor | recheck | fixed | learned | *true errors* |
|---|---|---|---|---|---|
| linear | 3031 | 3213 | 2654 | **2425** | 2192 |
| nonlinear | 1350 | 1318 | **1092** | 1152 | 1009 |

`learned` closed 72% and 58% of the distance from the governor alone to
the bound. It retried in 5 to 6% of trials.

Mean regret over the 12 earlier scenarios (linear \| nonlinear): governor
316 \| 173, recheck 321 \| 158, fixed 327 \| 160, learned 321 \| 165.

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted over 80 comparisons.

- **H1: supported.** -606 [-675, -537] and -198 [-229, -166], p = .002.
- **H2: supported.** -788 [-884, -696] and -166 [-191, -144], p = .002;
  and in all eight pattern-environment pairs.
- **H3: linear only.** -229 [-282, -180], p = .002. In the nonlinear
  environment `learned` is worse than `fixed`: +60 [41, 80], p = .002, all
  of it where every action changes at once (+12%).
- **H4: supported.** -32% and -24%, p = .002.
- **H5: supported.** Upper limits for `learned` 5.0% and -1.9%; for
  `fixed` 6.7% and -5.2%.

Both self-models qualify, and H3 holds in one environment, so `learned` is
the one adopted. The case for it over `fixed` is weak: which is better
depends on the world.

**Where it costs.** Against the governor alone, `learned` was
significantly worse in 6 of 24 short scenarios: linear mild changes (48
against 26 abrupt, 37 against 16 gradual), linear high noise (448 against
370) and three small differences where one action changes. It was better
in 2. Over long lives, when the same two actions change each time, it was
not significantly better than the governor alone.

## Limitations

- One family of environments. All changes here are constant moves, which
  this governor assumes.
- The utility function and the noise model are given to the agent.
- The self-model covers only whether answers are out of date. It does not
  represent the agent's reasoning or its decisions.
- `learned` and the governor were each developed over several experiments
  on this family of worlds, though always evaluated on new seeds.

## Interpretation

Self-knowledge is worth only what the agent can do with it. The same
self-model went from useless to clearly useful when the machinery under it
could act on a retry within a few outcomes. That is why Phases 7 and 8 had
to come first.

What it adds is narrow: a greedy agent never revisits an action that it
believes is poor, so it does not notice when that action has improved. The
self-model knows which of its beliefs are stale, and when checking pays.
This is directed exploration and has no bearing on awareness.

## Future experiments

- A different domain (Phase 10), the largest gap in all of this evidence.
- Why the record misleads when everything changes at once in the
  nonlinear environment.
- Worlds whose changes are not constant moves, with `learn_moves=True`.
