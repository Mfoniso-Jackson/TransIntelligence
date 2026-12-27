# Phase 9: a first, narrow self-model

Status: **one test run; not adopted.** The code is in
`transintelligence/meta_intelligence/self_model.py`, is optional, and is
off unless you use it. Tests: `tests/test_self_model.py`. Evidence:
[experiment 28](../experiments/exp28_self_model/RESULTS.md).

"Self-model" means a record the agent keeps about its own answers and
uses in decisions. It implies nothing about awareness or consciousness.

## What it represents

| The brief's list | Here |
|---|---|
| The environment | the governor's models (Phases 7 and 8) |
| Its own models | the model registry (Phase 8) |
| Its predictive limitations | **new:** for each action, whether the answer predates the last change, how often it was checked since, and the probability that it is out of date |
| Consequences of its actions | **new, in part:** what it would learn by retrying an action |
| Its reasoning processes | not represented |
| Its previous decisions | logged, but not modelled |

```
  governor --answer_sources()--> SelfModel --assess()--> doubt per action
     ^                                                        |
     |                                                        v
  outcome <---- retry an action <---- SelfModelInvestigator: is finding
                                      out worth what the retry gives up?
```

| Part | Responsibility |
|---|---|
| `AnswerSource`, `AdaptiveModelGovernor.answer_sources()` | Report where each answer comes from |
| `SelfModel` | Turn that into `SelfAssessment`s |
| `SelfModelInvestigator` | Retry when worth it. Fits `AdaptiveAgent`'s `investigator` slot |
| `RecheckInvestigator` | The rival without a self-model: retry everything a fixed number of times |

Both investigators need a manager that reports its sources, so they work
with the governor and not with the plain learner.

## What was found

1. The proposed first use, knowing one's own detection delay and
   false-alarm rate, could not have fixed the governor's failures by
   choosing thresholds.
2. Knowing which answers are unchecked beat a fixed schedule in the
   nonlinear environment, but not in the linear one.
3. The three targeted failures were not significantly reduced.

By the rule fixed in advance, that is not enough to adopt it.

The parts are established theory: value of information (Howard 1966) and
Bayesian updating. Applying them to the provenance of an agent's own
answers is this project's synthesis, not a claim of novelty.

## What would justify going further

A self-model that is itself learned and revised, from the agent's record
of being right or wrong. That needs runs with many changes, and should
again be compared with a simple rule that has no self-model.
