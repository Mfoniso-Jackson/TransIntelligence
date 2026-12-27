# Repository audit before Phases 7 and 8

State audited: commit `814b53e`, Python 3.13, 4 cores. Written before any
Phase 7/8 code. Everything under "verified" was executed, not read off
existing documentation.

## Verified

- **Tests**: 253 passed, 0 failed (74 s serial, 36 s when the test files
  are split into independent groups).
- **Experiments**: every `run.py` and follow-up script for experiments
  1-20 was run and the decimals in each `RESULTS.md` table compared
  with fresh output. Every table a current script prints reproduces to
  the precision shown. Tables that no script in the repository
  regenerates:
  - exp02 main table: values from before the `sensitivity()` fix, kept
    deliberately as the historical record. The current script prints the
    post-fix values.
  - exp05 noise sweep, rows sigma 0.30-0.70 (`run.py` stops at 0.20).
  - exp11 fitted-coefficient table, exp15 gamma sweep, exp16 per-chunk
    and exploration-check tables: one-off diagnostics that were never
    committed as code. They may be right but cannot be re-derived.

  None of these were altered.

## Capabilities

| Area | Status | Where |
|---|---|---|
| Entities, relationships, observations, states, events, contexts, frames | Implemented | `core/`, `representation/reference_frames/` |
| Relative and geometric reasoning | Implemented | `reasoning/relative`, `reasoning/geometric` |
| Change detection, segments, DTW | Implemented | `reasoning/temporal` |
| Causal graph, discovery, IV, front-door | Implemented (linear-Gaussian) | `reasoning/causal` |
| Counterfactuals | Implemented (additive noise) | `reasoning/counterfactual` |
| Dynamics models | Implemented, scalar state, **point predictions only** | `world_models/` |
| Planning, Monte Carlo simulation | Implemented | `planning/`, `simulation/` |
| Evidence and calibration checks | Implemented, **not consumed by any agent** | `verification/` |
| Epistemic records | Partial: `Claim`/`Evidence` exist; no belief with context, validity or revision history | `epistemic/` |
| Memory | Partial: storage and similarity retrieval; episodic and strategic are aliases of `InMemoryStore` | `memory/`, `storage/` |
| Closed-loop agent | **Missing**: `KernelAgent` stores a fixed-text step | `agents/` |
| Model lifecycle, diagnostics, revision, investigation | **Missing** | - |
| `prediction/`, `evaluation/`, `representation/graphs`, `representation/embeddings` | Empty placeholders | - |

## Integration gaps

1. The observe-predict-act-learn loop exists only inside experiment
   scripts (`BaseAgent` in exp13/19, `Agent` in exp16), re-implemented
   each time. Nothing in the kernel closes it.
2. Models have no identity, version, noise estimate or parameter
   uncertainty, so `CalibrationVerifier` has to be handed a noise level
   by the caller (exp18 used the environment's true one).
3. Adaptation is destructive everywhere it exists: experiments 13, 16
   and 19 discard all pre-change data. Exp19 measured the cost of that
   and named "softer retention" as untried.
4. Nothing separates an executed action from a proposed one, or handles
   late, missing or failed outcomes.

## Technical debt and inconsistencies

- **`CUSUMTemporalReasoner` detects shifts in a mean**, but exp13/16/19
  feed it *signed* residuals pooled over actions whose shifts have
  opposite signs. For a sign flip the pooled mean shift is close to zero
  by symmetry; what changes is the spread. This is a candidate cause of
  exp19's unexplained missed detections. A hypothesis at audit time,
  since tested in experiment 21's `monitoring_signal.py` and **refuted**:
  the cause was the detector's calibration data.
- `change_points()` returns the *alarm* time, not an estimate of the
  onset, and rescans the whole history on each call.
- `SQLiteMemoryStore` deserialises with `pickle`: only open database
  files you trust.
- `Confidence.value` is not range-checked.
- `related-work.md` section 7 says not to build Phase 8-9 code before an
  operationalization exists. For Phase 8 it now does: model revision
  decisions, scored by regret, false alarms and latency against simple
  baselines. For Phase 9 it still does not, so Phase 9 is not started.
- `docs/agent-loop.md`, `docs/intelligence-model.md` and
  `docs/architecture.md` are out of date relative to the code.

## Implementation sequence

1. Prediction records and a model with uncertainty, wrapping the existing ones.
2. Phase 7: action boundary, `ModelManager` interface, `AdaptiveAgent`.
3. Phase 8: beliefs and assumptions, registry, diagnostics, governor, investigation.
4. Experiment 21 (revision), 22 (investigation), 23 (integration).
5. Documentation.
