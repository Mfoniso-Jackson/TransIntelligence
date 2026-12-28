# Phase 10: transfer across domains

**Status: tested once (experiment 33). Mostly negative.**

| finding from the home environments | in three new domains |
|---|---|
| a self-model that tracks stale answers lowers regret | **transfers**: -24 to -27% in all three |
| per-action governance beats the older governor | does not: not significant in two, reversed in one |
| the governors beat a calibrated reset | does not: one of three |
| the adopted system beats discounted LinUCB (home: -42%, -81%) | reversed: +28%, +58%, +113% |

Full account: [experiment 33](../experiments/exp33_transfer/RESULTS.md).
What to do about it: [phase10-blueprint.md](phase10-blueprint.md).

## What was built

- `environments/domains/`: `order_routing`, `congestion` and `sources`,
  behind one small interface (`interface.py`): actions, state, expected
  outcome, step.
- `transintelligence/domains/scaling.py`: `ScalingAdapter`, the only thing
  between a domain and the kernel. It rescales states and outcomes from a
  warm-up, so settings expressed in home units keep their meaning.
- `experiments/exp33_transfer/linucb.py`: the outside rival.

## What it does not cover

States of more than one number, actions with lasting effects, planning,
structure inference, carrying *experience* from one domain to another, and
real data. "Transfer" here means that a method with frozen settings still
works, not that anything learned in one domain helped in the next.
