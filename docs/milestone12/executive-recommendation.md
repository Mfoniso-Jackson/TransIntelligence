# 18. Recommendation

30 December 2026.

| | Verdict | Because |
|---|---|---|
| **The paper**: corrections, outside reader, then a venue | **Proceed** | 67 of 67 numbers trace; corrections are small; nobody outside has checked it |
| **Ten customer conversations** | **Proceed** (the user's) | cheap, and every commercial question hangs on them |
| An audit of past orders | **Investigate** | plausible, unproven, easily copied |
| **Experiment 49** | **Defer** | measure is biased, question is known, little to win |
| Decision layer, monitor of assumptions, experiment 50 | **Defer** | wait for 49 |
| Experiment 47 | **Defer** | only if a reviewer asks |
| Our manager for ordering; AI-model routing; a platform; more route experiments | **Abandon** | lost, too small, unsupported, answered |

## The questions asked

**What has been demonstrated?** On real network routes our manager had about a third less regret than LinUCB, repeated on independent networks: a fraction of a millisecond. In our simulations it leads clearly. Across the programme, simulated advantages did not predict real ones.

**What has not?** That the method is new. That it wins in general: it lost at ordering by 6%, and on stable routes a long memory beats it. That anyone would pay. That a system can tell in advance whether adapting pays.

**Strongest scientific opportunity?** The paper as a record of how an advantage shrank and partly returned. Not a new theory of adaptation.

**Strongest commercial opportunity?** An audit of past orders for bakeries with several branches. The bar is low: it is only the best of five weak cases.

**Is experiment 49 worth running?** Not now. A perfect chooser would have gained **0%** in 179 shops and **13.6%** of regret on 65 route pairs, about 0.1% of latency. Others have asked the question with better tools. A [redesign](experiment49-design.md) is ready should the reading leave a gap.

**Publish first?** The paper, after an outside reader.

**Build next?** Nothing new. One command per published table, for the outside reader.

**Abandon?** See the table.

**The single most valuable action?** **Find one person outside the project to rerun a table and attack a rival.** It gates the paper, and no amount of our own work can replace it.

## The three gates

| Gate | State |
|---|---|
| Publication: can we defend it, and can others reproduce it? | **Half passed.** Defended; not reproduced by others. One open risk: TMLR expects ideas, claims and results to come from people |
| Novelty of 49 | **Not passed** |
| Demand | **Not tested** |

## What kind of statement is what

- *From experiments:* what is demonstrated, the ceilings, ordering lost.
- *From arithmetic:* the bias in the headroom formula.
- *From reading, partly excerpts:* 49 is not new; the market is occupied.
- *Judgement:* the ranking of markets, the roadmap.
- *Assumption, for customers to test:* that bakeries with branches would pay.
