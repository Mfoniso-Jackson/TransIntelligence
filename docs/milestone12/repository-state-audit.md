# 1. Repository state

30 December 2026, at `main` = `2ddaaa6`. Checked by the assistant that wrote most of this code, so this is **not an independent audit**.

| Item | State | How checked |
|---|---|---|
| Branches | work branch equal to `main` when the audit began; two stale `codex/...` branches | git |
| Pull requests | none open; 25 closed, all merged (#23 experiment 46 and Milestone 11, #24 experiment 48 and CI, #25 paper draft 3) | GitHub API |
| Issues, releases | none | GitHub API |
| CI | latest runs green: Python 3.11 without numpy, 3.13 with it | GitHub API |
| Tests | **605 passed**, run here in four parts, with the authors' packages for experiment 42 present | executed |
| Paper against outputs | **67 quoted numbers found in the saved outputs, none missing** | [check_paper.py](audit/check_paper.py), [output](audit/check_paper.txt) |

The brief's baseline is confirmed: 46 and 48 merged, 47 designed but never run (its output folder is empty), 49 proposed only.

## Reproducibility

| Experiment | Rerun | Result |
|---|---|---|
| 46 | clean clone, all five arenas (Milestone 11) | identical |
| 48 | the headroom table only (this audit) | identical. The main comparison has been run once |
| 36 | full rerun (this audit) | identical, all 51 lines. A first try had been cut off by a time limit |
| 37, 38, 42 to 45 | the real-network comparisons with the rivals quoted in the paper ([script](audit/rerun_units.py), [output](audit/rerun_units.txt)) | every difference and interval repeated, to within 0.1 points |
| 33 to 35, 39 to 41; simulated parts and clicks of the others | not rerun in this audit | tests cover the code, not the published numbers |

All reruns used this environment. Nobody outside the project has rerun anything. Real-data tables need downloads; a fetch script exists for the AWS data (one archive verified) and for RIPE Atlas.

## Inconsistencies found

Nothing in existing results was changed. **Items 1 to 6 have since been corrected**; 7 is now explained in the README, not changed in code.

1. The paper's abstract says "fourteen experiments". Sections 4 to 6 use experiments 33 to 46 and 48: **fifteen**.
2. The abstract says that from the first experiment outside our simulator on, everything was committed beforehand. Section 3 and the ledger say that **experiment 45's plan and results share one commit**.
3. Ledger: claim 21 stands before 20; the heading "Experiments 33 to 46 in detail" also covers 48; the row for 48 has cells in the wrong columns; no dated note records that 48 was added.
4. `milestone11/publication-strategy.md` is out of date: it speaks of pull request #23 as open and says that TMLR's pages could not be read. They have now been read ([external review](external-review-protocol.md)).
5. `milestone11/commercial-validation.md`: the ranking table is not in order (13 stands before 15 and 14).
6. README stops at experiment 44. It does not mention 45, 46 or 48, nor say in one place which manager to use for what.
7. The recommended manager is put together in an experiment's file (`exp43_never_locked_out/players.py`); the library offers its parts, but no ready-made version.

## Unfinished

Experiment 47 (randomised rivals on language models), the paper's open items, an archived release, an outside reader, customer conversations.
