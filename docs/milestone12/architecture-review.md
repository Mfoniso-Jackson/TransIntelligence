# 10. Could the code carry a layer that decides whether to adapt?

**Yes, with one small wrapper and no change to the managers. Whether it should is another matter: no result supports it yet.**

## The proposed chain against what exists

| Step | Exists | Missing |
|---|---|---|
| Observation | `Perceiver`, stores, late feedback | outcomes that never arrive do not expire; outcomes known only as "at least this much" cannot be stated |
| Reliability of assumptions | `monitor.py`, `diagnostics.py` | serve only the old governor; no bound on false alarms |
| Change | drift rates in `DriftingModelManager` | an explicit statement "this has changed", deliberately absent |
| Headroom | nothing in the library | a replay evaluator |
| Value of a decision | `revision_value.py`, `investigation.py`, `LookaheadValues` | a price of adapting as a whole |
| Adapt, keep, investigate, fall back, abstain | probing; `reliable()`; the agent explores if a model is not reliable and abstains if every action is rejected | *fall back* and *keep* |
| Outcome, learning | `receive_feedback`, `ModelUpdate` | predicted against realised benefit |

## The parts

| Part | Keep for | Note |
|---|---|---|
| `DriftingModelManager` (302 lines) | default model for repeated choices | forgets at a learned speed, so it never fully "keeps" |
| `BoundedRechecks` (106) | guard against never retrying an option | experiment 43 |
| `AdaptiveModelGovernor` (486) | records, prices and undoes revisions | loses to simpler methods on outcomes; do not extend |
| `BeliefMonitor` | explicit beliefs with evidence | not needed for choosing |
| `diagnostics.py`, `monitor.py` | experiments 21 to 28 | would need sequential tests with bounded false alarms |
| Agent and planner interfaces | unchanged | `ModelManager` is a protocol, so a wrapper fits |

**Overlap.** Value of information appears in `investigation.py` and `revision_value.py`, and in the governor's pricing. They answer different questions (try an option; replace a model), so they stay. A third copy for headroom would be a mistake. The generations of managers should **not** be merged: old experiments depend on them.

**Limits that matter more than this layer.** The agent's encoder reduces a state to one number; the managers accept several, the agent does not. Actions form a small fixed list, unsuited to order quantities (48).

## Smallest change

If experiment 49 were approved: a function in the experiment's folder that replays rules on a record and returns a predicted benefit with an interval. **Nothing in the library.** Only after a success would a wrapper around `ModelManager` be justified, as in the [specification](minimal-prototype-specification.md).
