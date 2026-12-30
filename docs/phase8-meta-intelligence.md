# Phase 8: meta-intelligence

Status: **implemented** (`transintelligence/meta_intelligence/`). Tests:
`tests/test_meta_intelligence.py`,
`tests/test_local_and_priced_revision.py`. How well it works is a separate
question, answered in [adaptive-model-governance.md](adaptive-model-governance.md).

"Meta-intelligence" here means one operational thing: keeping records
about the system's own models, testing them against outcomes, and acting
on the result. It is not self-awareness and no claim of that kind is made.

## Structure

```
              scored outcomes (ResidualRecord)
                          |
      +-------------------+--------------------+
      v                   v                    v
 uncertainty.py      diagnostics.py       monitor.py
 what kind of        what is wrong,       beliefs, and
 "not sure"          since when           assumptions
      |                   |
      +---------+---------+
                v
          controller.py  <------> model_registry.py
          retain, update,          versions, lineage,
          challenge, switch,       evaluations, rollback
          roll back, suspend
                ^
                |
          investigation.py   is it worth finding out more?
```

The brief proposed a separate `revision.py`. Its role is split between
`controller.py` (the decision) and `interfaces.py` (the vocabulary),
because a separate file would have held only one of the two.

## Beliefs and assumptions: `monitor.py`

- `Belief` wraps the existing `Claim` and adds source, time, context,
  validity conditions and every earlier confidence.
- `BeliefMonitor` pools evidence and counter-evidence in log-odds.
  Repeats of one observation count once. `recent=n` lets old evidence
  lapse, for beliefs about a world that changes. `out_of_scope` lists
  beliefs whose validity conditions no longer hold.
- `AssumptionMonitor` tests what a model takes for granted against its
  errors: linearity, stationarity, independence, Gaussian noise and
  complete observation. A pass is reported as *consistent*, not
  confirmed. Causal identification is reported as *untestable*, because
  prediction errors cannot reveal unobserved confounding.

Confidence is bookkeeping about the evidence supplied. It is not a
measurement of truth.

## Uncertainty: `uncertainty.py`

Reported in separate fields and never combined:

| Kind | Where | Usual response |
|---|---|---|
| Aleatoric | `aleatoric_sigma` | none: more data will not help |
| Epistemic | `epistemic_sigma` | more data |
| Calibration error | `calibration` (`CalibrationVerifier`) | the stated numbers are wrong |
| Bias | `mean_z` | look for change or misspecification |
| Misspecification, distribution shift | the `Diagnosis` below | another form, or a new model |
| Insufficient evidence | `sufficient_evidence` | wait |

## Diagnosis: `diagnostics.py`

Two alarms, both existing primitives: `CUSUMTemporalReasoner` on signed
standardised errors and `CalibrationVerifier` on recent ones. After an
alarm, a maximum-likelihood scan estimates the onset and the pattern
since then gives the label: `healthy`, `random_error`, `transient_noise`,
`gradual_degradation`, `abrupt_change`, `misspecification` or
`insufficient_data`. Only gradual, abrupt and misspecification call for
revision. Labels are heuristics: soon after an alarm, abrupt and gradual
change are genuinely hard to tell apart.

A separate test, `consistent_error_p_value`, asks whether each action's
errors lean one way. The governor suspends a model only if they do, since
louder noise alone does not mean the model is wrong (experiment 24).

## Registry: `model_registry.py`

Each `ModelRecord` has an id, type, version, training-data reference,
time, assumptions, evaluations (metrics and calibration status), status
history, parent and reason for revision. Nothing is deleted.

```
 CHALLENGER --promote--> ACTIVE <--reinstate-- DEGRADED
     |                     |  \--diagnosis-->     |
     v                     v                      v
  REJECTED            SUPERSEDED               RETIRED --rollback--> ACTIVE
 (not better)      (newer refit of it)     (replaced, may be recalled)
```

`SUPERSEDED` was added to the five states asked for. Without it, every
routine refit would leave a "retired" model to be re-tested later.

## Governor: `controller.py`

`AdaptiveModelGovernor` is a `ModelManager`, so it drops into
`AdaptiveAgent`. A diagnosis never replaces a model. It opens a challenge
in which the incumbent keeps serving. See
[adaptive-model-governance.md](adaptive-model-governance.md).

`RevisionAction`: retain, update, train_challenger, switch, rollback,
suspend, request_evidence.

Two parts decide how much to revise, and whether it is worth it
(experiment 27):

- `local_revision.py`: `still_valid` finds the actions whose newer data
  does not contradict the older, so both can be used. On by default;
  `GovernorConfig(local_alpha=None)` relearns every action.
- `revision_value.py`: `RevisionValue` holds the price of a replacement,
  how outcomes are valued and how long the agent will act. Optional.

A decision's `overturned` lists the actions a refit stopped answering
from data before the change.

## Per-action governor: `per_action.py`

`DriftingModelManager` ([phase10-transfer.md](phase10-transfer.md)) is a
simpler alternative to both governors that expects gradual change. It is the
recommended manager since experiment 35, used with `ShortLivedAnswers` and
`SelfModelInvestigator`, and since experiment 43 with the latter wrapped in
`BoundedRechecks(inner, utility, budget=3e-4, first_look=30)` (`rechecks.py`). That retries an
option soon after a bad surprise, then ever less often, and every option within a budget. `budget` is in
units of the outcome per step, so scale outcomes first. It needs a manager with `last_outcome(action)`,
which `DriftingModelManager` has. The governors remain available, and are needed where
revisions must be recorded, priced or rolled back.

`PerActionGovernor` is another `ModelManager`. Each action has its own
model, evidence and revisions, so several changes can be handled at once.
It has much less regret than `AdaptiveModelGovernor` in the worlds tested
(experiment 30), but takes one functional form as given and has no recall,
pricing, suspension or registry. `revisions` is its audit trail. It is not
the default; pass it to `AdaptiveAgent` as the model manager.

`PerActionConfig(learn_moves=True)` makes it judge each change afterwards
and keep a record, `move_probability()`, of how often changes are constant
moves (experiment 31).

## Investigation: `investigation.py`

`choose_investigation` is the general rule: take the option with the best
positive net value, else none, so investigation ends by itself once
nothing is worth its cost. `InvestigationKind` names six kinds of option.
**Only probing an action has an estimator of its value.** For the others
(simulation, comparing models, asking a person and so on) the caller must
supply expected value and cost.

| Investigator | Probes |
|---|---|
| `RandomInvestigator` | at random |
| `PeriodicInvestigator` | on a schedule |
| `UncertaintyInvestigator` | the least certain action, past a threshold |
| `ValueOfInformationInvestigator` | when the expected improvement in later decisions exceeds the price (Howard 1966) |
| `LearningInvestigator` (`learned_change.py`) | the same, with one joint belief about which actions changed. **Preferred** (experiment 25). It also learns the rate and size of change, which showed no measurable benefit |

The uncertainty and value-of-information policies share one belief: per action, the probability that its
effect has changed since the model learned it. The doubt is cleared once
a new model has learned the action.

## Not implemented

- Automatic response to violated assumptions. `check_assumptions` reports
  them. The governor acts on diagnoses, not on that report.
- Value estimates for investigations other than probing.
- Any model of the system's own reasoning. Phase 9's self-model covers
  only its answers ([phase9-self-model.md](phase9-self-model.md)).
