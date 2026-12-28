# Phase 7: integrated agency

Status: **implemented** (`transintelligence/agents/`,
`transintelligence/prediction/`). Tests: `tests/test_adaptive_agent.py`,
`tests/test_exp23_integrated_agency.py`.

Before this phase the observe-predict-act-learn loop existed only inside
experiment scripts, rewritten each time. `AdaptiveAgent` closes it once,
from components that mostly existed already.

## The loop

```
 observations                                              late or missing
      |                                                    feedback is fine
      v                                                            |
  Perceiver --> State --> StateHistory                             v
                  |                                       receive_feedback()
                  v                                                |
      recall --> ReasoningComponent*  --> Finding                  v
                  |      (only if applicable)                   Outcome
                  v                                                |
      ModelManager.predict --> Prediction                          |
                  |                                                |
                  v                                                |
      Investigator? / RecedingHorizonPlanner --> Decision          |
                  |                                                |
                  v                                                |
      GuardedExecutor: validate, then act --> ExecutionResult      |
                                                                   |
      ModelManager.observe  <--------------------------------------+
      (refit, or govern: see phase8-meta-intelligence.md)
```

## What is kept apart

| Stage | Record | Says |
|---|---|---|
| Observation | `Observation` | what was seen |
| Representation | `State` | values, with which were observed and which carried forward |
| Inference | `Finding`, `Belief` | what was concluded, by which component, how surely |
| Prediction | `Prediction` | expected outcome, noise and parameter uncertainty, which model |
| Decision | `Decision` | action, kind (exploit, explore, investigate, abstain), reason, alternatives, rejections |
| Action | `ExecutionResult` | whether it ran, and if not why |
| Outcome | `Outcome` | what followed, and the prediction error |

A prediction is never stored as an observation, and only an action that
actually ran can be learned from, once.

## Interfaces

All are protocols in `agents/interfaces.py` unless noted.

| Interface | Responsibility | Implementations |
|---|---|---|
| `Perceiver` | observations to `State` | `LatestValuePerceiver` |
| `ReasoningComponent` | wraps any reasoner; `applicable()` decides whether it runs | `DriverInference` (experiment 23) |
| `ModelManager` | owns the dynamics model: `predict`, `known_actions`, `reliable`, `observe` | `RefittingModelManager`, `AdaptiveModelGovernor` |
| `Investigator` | may replace the chosen action by a `Probe`; told of outcomes and of model changes (`revised`) | five, see Phase 8 |
| `ActionConstraint` (`actions.py`) | vetoes a request with a reason | `PredicateConstraint` |
| `ActionValidator` (`actions.py`) | permitted actions plus constraints | - |
| `GuardedExecutor` (`actions.py`) | the only path to the outside | - |
| `ProbabilisticDynamicsModel` (`world_models/`) | wraps the existing dynamics models, adding noise and parameter uncertainty | - |

`ModelManager` is the seam that matters. The plain learner, the
experiment baselines and the Phase 8 governor all fit it, so the agent
does not change when the way it manages models does.

## Action safety

- Every action passes the validator before the backend is called.
- An irreversible action is refused unless an approver was supplied and
  says yes. A model's prediction can never be enough on its own.
- `dry_run` records what would have happened and does nothing.
- A backend error becomes a `FAILED` result. It is neither raised into
  the loop nor learned from.
- A rejected action is dropped and the agent chooses again. If none is
  left it abstains.

Reversibility is declared by whoever configures the agent. The kernel
cannot detect an irreversible action that was not declared as one.

## Reused

`ObservationStore`, `StateHistory`, `EventStore`, any `PersistentStore`
(including `SQLiteMemoryStore`), `RecedingHorizonPlanner`,
`LinearDynamicsModel`, `NonlinearDynamicsModel`. `KernelAgent` is untouched.

## Limitations

- Dynamics models take a scalar state, so an `encoder` must reduce the
  `State` to one number.
- Candidate actions are a fixed, discrete list.
- Decisions maximise the utility of the *mean* prediction. Uncertainty
  steers investigation and model revision, not risk aversion.
- An agent's probe replaces the action it would have taken. Experiment 22
  studies the other case, where a probe is bought separately.
- Everything so far runs in simulation. No real external backend exists.

## Since experiment 36: rewards along the way

`score_fn` and `depth` judge a plan by the state it ends in. Where actions
have a price or lasting effects, pass `values`, an `ActionValues`, instead:

- `LookaheadValues(reward, horizon, low, high)` adds up `reward(action,
  next_state)` over `horizon` steps. It works for a one-number state.
- `PlannedInvestigator(inner, values)` makes any investigator judge probes
  the same way.

Without `values` nothing changes. Tested in
[experiment 36](../experiments/exp36_assembled_agent/RESULTS.md).
