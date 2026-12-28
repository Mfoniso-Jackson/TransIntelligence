# Phase 10: transfer across domains

**Status: milestone reached, in simulation.** The governors did not transfer
(experiment 33). Their simpler successor, which expects gradual change,
narrowly missed the milestone (experiment 34) and then reached it
(experiment 35). It is the recommended model manager. Still untested:
actions with lasting effects, and real data.

## Experiment 35: doubting answers that have not been checked

`DriftingModelManager` could conclude, from the option it was using, that
nothing changes, and stop checking the others. `least_doubt` prevents that.
One frozen configuration, 120 new seeds, ten kinds of changing domain, four
of them new:

| | result |
|---|---|
| no more than 10% worse than LinUCB in every kind (the milestone) | shown in 10 of 10: **reached** |
| significantly better than LinUCB | 8 of 10; 20% less regret on average |
| against the governor with its self-model, at home | not worse in any of four tests, better in three |
| where nothing changes, against experiment 34's version | **14% more regret**: the price of doubt |

Full account: [experiment 35](../experiments/exp35_doubting_unchecked_answers/RESULTS.md).

## Experiment 34: expecting change instead of detecting it

`DriftingModelManager` against discounted LinUCB, in generated domains that
no method had been tuned on, one frozen configuration each:

| | result |
|---|---|
| against the present system, away from home | **35% less regret** |
| against the present system, at home | **6 to 16% less** |
| against LinUCB, six kinds of changing domain | better in 2, worse in 0, inconclusive in 4 |
| no more than 10% worse than LinUCB in every kind (the milestone) | shown in 4 of 6: **missed** |

By the rule fixed in advance it is available but not the default. Full
account: [experiment 34](../experiments/exp34_expecting_drift/RESULTS.md).

## Experiment 33: the governors away from home

| finding from the home environments | in three new domains |
|---|---|
| a self-model that tracks stale answers lowers regret | **transfers**: -24 to -27% in all three |
| per-action governance beats the older governor | does not: not significant in two, reversed in one |
| the governors beat a calibrated reset | does not: one of three |
| the adopted system beats discounted LinUCB (home: -42%, -81%) | reversed: +28%, +58%, +113% |

Full account: [experiment 33](../experiments/exp33_transfer/RESULTS.md).
The plan that followed: [phase10-blueprint.md](phase10-blueprint.md).

## What was built

- `environments/domains/`: `order_routing`, `congestion` and `sources`,
  behind one small interface (`interface.py`): actions, state, expected
  outcome, step.
- `transintelligence/domains/scaling.py`: `ScalingAdapter`, the only thing
  between a domain and the kernel. It rescales states and outcomes from a
  warm-up, so settings expressed in home units keep their meaning.
- `experiments/exp33_transfer/linucb.py`: the outside rival.
- `transintelligence/meta_intelligence/drift.py`: `DriftingModelManager`, a
  `ModelManager` with a Kalman filter per action at each of several rates of
  change, serving whichever has predicted best; and `ShortLivedAnswers`,
  which lets `SelfModelInvestigator` use its growing uncertainty.
- `environments/domains/generated.py`: eleven kinds of generated domain.
- `experiments/exp34_expecting_drift/players.py`: one loop in which every
  method plays every place, at home or away.

## What it does not cover

States of more than one number, actions with lasting effects, planning,
structure inference, carrying *experience* from one domain to another, and
real data. "Transfer" here means that a method with frozen settings still
works, not that anything learned in one domain helped in the next.
