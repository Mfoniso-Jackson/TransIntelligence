# Repository audit

30 December 2026. Everything here was read or run for this audit unless it says otherwise. The auditor wrote most of the audited code: an AI assistant working in this repository. **It is not an independent audit** and does not replace a reader from outside.

## State

| | |
|---|---|
| `main` | `f91d645`, the merge of pull request #22 |
| Working branch | `claude/sleepy-faraday-yehhng`, at `3d3cfd7` before this milestone |
| Merged pull requests | #1 to #22 |
| Open | **#23, experiment 46**, not merged; one review comment, dealt with in the [audit](experiment46-independent-audit.md) |
| Other branches | two old `codex/initialize-...` branches, untouched |
| Issues | none open |
| Size | about 6,000 lines of library, 6,350 of tests, 46 experiments |
| Continuous integration | **none.** Tests run only when someone runs them |
| Dependencies | library: none beyond Python 3.11. Some experiments: numpy; data preparation: pyarrow |

## What is implemented

| Capability | Where | Tested | Used by the agent | Evidence |
|---|---|---|---|---|
| `DriftingModelManager` | `meta_intelligence/drift.py` | yes | yes (36) | 34 to 46. For each action, a bank of filters with different drift rates; the best predictor serves |
| `ShortLivedAnswers` | `drift.py` | yes | yes | 35. A minimum of doubt about unchecked answers |
| `SelfModel`, `SelfModelInvestigator` | `self_model.py` | yes | yes (36) | 28, 32, 33. **Narrow**: which answers are unchecked, and what checking is worth |
| `BoundedRechecks` | `rechecks.py` | yes | **no** | 43, 44. Two retry rules around the investigator. Never run inside `AdaptiveAgent` |
| `AdaptiveModelGovernor` | `controller.py` | yes | yes (23, 36) | 21 to 29. Registry, challengers, rollback, priced revision. Did not transfer |
| `PerActionGovernor` | `per_action.py` | yes | not in an experiment | 30 to 33. Did not transfer |
| Learned change behaviour | `learned_change.py` | yes | no | 31; no effect in 33 |
| `AdaptiveAgent` | `agents/adaptive.py` | yes | - | 23, 36: two experiments, both simulated |
| `ModelManager` | `agents/interfaces.py` | through its users | - | a protocol: `known_actions`, `predict`, `reliable`, `observe` |
| `ScalingAdapter` | `domains/scaling.py` | yes | no | 33 to 46: units removed with a warm-up |
| World models | `world_models/` | yes | yes | linear, nonlinear, several numbers of context (`ContextForm`) |
| Value of information | `investigation.py`, `planned_investigation.py`, `revision_value.py` | yes | yes | 22, 25, 27, 36 |
| Diagnostics, uncertainty, assumptions | `diagnostics.py`, `uncertainty.py`, `monitor.py` | yes | through the old governor | 21, 24. **The recommended manager uses none of them** |
| Guarded execution | `agents/` | yes | yes | no unvalidated prediction can run an irreversible action |

The last row but one is this milestone's opening: the project owns assumption monitors, and its best method does not consult them.

## Data

| Data | Type | State |
|---|---|---|
| First simulator, generated domains, stock and upkeep worlds | synthetic | seeds separated by experiment, no later than 1859 used; the generator itself is familiar |
| AWS links and routes (CALM) | real | the regions of 37, 38, 42, 43 are **used up**; Paris, Seoul and Sydney are unseen; same dates for all |
| RIPE Atlas, 20 groups | real | the 18 test groups **used** (44, 45, 46); other servers unseen, but the same kind of problem |
| KuaiRand clicks | real users | used in 37 |
| SPROUT | AI models | development |
| RouterBench, LLMRouterBench, R2-Bench, EmbedLLM | AI models | **used** in 39, 40, 41 |
| FreshRetailNet-LT | real sales | downloaded. 123 stores looked at for screening; 299 for development and **635 held out, not looked at** (split by hash, `fresh_retail_split.py`) |

## Tests and reproducibility

| Run | Result |
|---|---|
| Clean clone of `3d3cfd7`, new environment (Python 3.13, numpy 2.6.0, pytest 9.2.0) | **563 passed, 4 skipped** (they need the packages of other authors) |
| This branch with milestone 11's additions, other authors' packages present | **574 passed**, none skipped |
| Experiment 46 from the clean clone | see its [audit](experiment46-independent-audit.md) |
| Experiments 1 to 45 | **not rerun for this audit**, apart from the three LinUCB comparisons of 43 and 44, whose averages for our method came out the same |

- Every experiment from 21 on has a script, fixed seeds and committed output. Experiments 1 to 20 keep their results in the text only.
- Third-party data are not in the repository, for licence reasons. The download steps for some are described in words in `docs/real-data.md`; the scripts that fetched the CALM regions were **not committed**. That is a gap for an outside reader.
- Two tests need packages by third parties, and are skipped without them.

## Does the paper match?

Compared by eye with the write-ups of the experiments: the abstract's numbers, Tables 1 to 4 and the limitations. They agree, with DAL as corrected in experiment 45. Three points remain:
1. The paragraph on randomised rivals and the 40% figure for routes (43) are only in pull request #23. On `main` the paper still says 49% and calls the rival untested.
2. The reproducibility section said "experiments 33 to 45"; corrected to 46 on this branch.
3. The introduction speaks of "rules fixed beforehand"; it should add that the record is our own git history.

`docs/findings.md`, `docs/research-agenda.md` and `docs/phase10-transfer.md` repeat experiment 42's "40% less than DAL". Each carries the correction in its entry for experiment 45, but a reader who stops at 42 is misled. The [ledger](evidence-ledger.md) now rules.

## Debt, by weight

**Research**
1. No outside reader has reproduced anything.
2. All real evidence for a lead comes from latency, one kind of problem with few actions and no lasting effects.
3. The recommended configuration has never run inside the agent.
4. Experiment 47, randomised rivals for AI models, is **paused before its test**. No result exists.
5. Choices between experiments were adaptive; no correction covers the sequence.

**Engineering**
1. No continuous integration.
2. Data download scripts are missing for the network data.
3. Three generations of managers live side by side. Harmless, and needed to reproduce the record; the README should say which one to use.
4. Outcomes that never arrive, or arrive only as a bound ("at least this much"), cannot be expressed. See the [architecture assessment](architecture-assessment.md).
