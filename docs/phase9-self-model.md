# Phase 9: a first, narrow self-model

Status: **adopted for use with `PerActionGovernor`, after three tests;
not with `AdaptiveModelGovernor`.** The code is in
`transintelligence/meta_intelligence/` (`self_model.py`,
`self_record.py`), is optional, and is off unless you use it. Tests:
`tests/test_self_model.py`, `tests/test_self_record.py`. Evidence:
experiments [28](../experiments/exp28_self_model/RESULTS.md),
[29](../experiments/exp29_long_lived_self_model/RESULTS.md) and
[32](../experiments/exp32_self_model_per_action/RESULTS.md).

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
| `LearnedSelfModel`, `RecordKeepingInvestigator` | The same, with its assumptions revised from the record of which answers held or failed |
| `RecheckInvestigator` | The rival without a self-model: retry everything a fixed number of times |

Both investigators need a manager that reports its sources, so they work
with the governor and not with the plain learner.

## What was found

With `AdaptiveModelGovernor` (experiments 28 and 29):

1. The proposed first use, knowing one's own detection delay and
   false-alarm rate, could not have fixed the governor's failures by
   choosing thresholds.
2. Knowing which answers are unchecked beat a fixed schedule in the
   nonlinear environment, but not in the linear one.
3. The three targeted failures were not significantly reduced.

By the rule fixed in advance, that is not enough to adopt it.

4. Learning the self-model from its own record, over about 40 changes, did
   not help either (experiment 29).
5. Even perfect knowledge of its answers' errors made the agent worse,
   while a learner told what had changed had 60 to 73% less regret. The
   limit is how fast the governor notices and absorbs change.

With `PerActionGovernor`, which is quick enough (experiment 32):

6. The same self-model cut regret over long lives by 20% (linear) and 15%
   (nonlinear) against the governor alone, and beat a simple retry rule.
   By the rule fixed in advance it is adopted.
7. Learning from its own record beat fixed assumptions in the linear
   environment (-9%) and lost to them in the nonlinear one (+5%).
8. It costs regret where changes are mild or noise is high in short
   linear runs.

The parts are established theory: value of information (Howard 1966) and
Bayesian updating. Applying them to the provenance of an agent's own
answers is this project's synthesis, not a claim of novelty.

## What would justify going further

The self-model earned its place again in three new domains (experiment 33,
-24 to -27%), though the system it belongs to lost to a standard method
there. Its reasoning and its decisions are still not
represented, and nothing yet shows that representing them would help.
