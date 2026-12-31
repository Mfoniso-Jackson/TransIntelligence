# Evidence ledger, experiments 1 to 48

30 December 2026. **This is the authoritative list of what the project may claim.** A claim that is not here, or is stated more strongly than here,
should not be made. Add a row for each new experiment; change a class only with a dated note at the end.

## How to read it

**Class.** *Strong*: planned beforehand, significant after correction, and repeated on data that was new at the time, or survived rivals tuned in hindsight.
*Partial*: planned and shown, but in one setting, or narrowly, or with a named exception. *Unsupported*: tested and not shown. *Contradicted*: the evidence points the other way. *Untested*.

A class holds **within its evidence type**. "Strong" on type A says nothing about the real world.

**Type.** A: synthetic simulation, written by us. B: real network measurements. C: real user logs. D: AI-model routing data. E: the integrated agent (all in our simulations). F: published rivals.

**Planned?** Whether the design was committed before the results, checked in the git history. For experiments 1 to 20 and 45, design and results are in one commit, so this **cannot be shown**. For 21, the
write-up arrived in the design's commit. From 22 on, except 45, the design commit comes first. This is a private record in our own repository, not an external registration.

**Statistics.** From experiment 21: paired differences, percentile bootstrap 95% intervals, sign-flip permutation tests, Holm correction within each experiment. Experiments 1 to 20 report means over seeds, mostly without intervals.
Negative means less regret for ours.

## The main claims

| # | Claim | Class | Type | Evidence |
|---|---|---|---|---|
| 1 | On network routes, the recommended manager (`floored`) has less regret than discounted LinUCB with settings fixed beforehand | **Strong** | B | 43: -62 to -70%, 18 blocks. 44, independent networks, nothing retuned: -32 to -42%, 18 groups. Holds under a t-test, Wilcoxon, bias-corrected intervals and leaving out any unit ([audit](experiment46-independent-audit.md)) |
| 2 | ... and than LinUCB with its best settings in hindsight | **Partial** | B | 43: -49% [-79, -22], on a wider grid -40% [-71, -11]. 44: -26% [-47, -7], p = .04, or .08 in experiment 46's family. Not on the routes of 42 |
| 3 | The gain on routes is large in absolute terms | **Contradicted** | B | 0.2 to 0.5 ms on routes of 125 to 134 ms |
| 4 | It helps where one route is nearly always best | **Contradicted** | B | 44: ahead of LinUCB 0.998 in 1 of 30 such pairs |
| 5 | In simulated changing domains the manager beats discounted LinUCB | **Strong** | A | 35: -20% [-22, -18], 120 seeds. 42: -31%, and -17% in hindsight. 46: rivals exploring at random, -21 and -24%, new seeds |
| 6 | Its predecessors, the governors, transfer to other domains | **Contradicted** | A | 33: 28 to 113% *more* regret than LinUCB |
| 7 | Each of four parts of the assembled agent earns its place | **Partial** | A, E | 36: costs of removal 3.5 to 59.2 points, all p = .0005. One experiment, in worlds built so that each part could matter |
| 8 | The assembled agent beats a simpler rival with the same planner | **Partial** | A, E | 36: 5.6 against 8.9, and 7.6 in hindsight. Level in stock-keeping with drift or jumps |
| 9 | Better than GLR-klUCB | **Strong** in A, **partial** in B | A, B, F | 42: domains -46%, and -45% in hindsight; routes -75%, but -13% [-43, +31] in hindsight |
| 10 | Better than DAL | **Partial** in A, **unsupported** in B | A, B, F | See "DAL" below |
| 11 | Better than learners built for change at choosing AI models | **Partial** | D, F | 40: +0.62 and +0.59 points of 100. Level with one of them in hindsight |
| 12 | Better than simple practice at choosing AI models | **Unsupported** | D | 41: against test-then-commit +0.49 [-0.24, +1.30]; against a running average +0.50 [+0.06, +1.07], p = .20 |
| 13 | It improves on real user interaction logs | **Unsupported** | C | 37: lowest mean, 10 blocks, one of six differences significant |
| 14 | Randomised exploration would have beaten us | **Contradicted**, for few actions and little context | A, B, F | 46. Untested for AI models (47 is paused) |
| 15 | A self-model, meaning a record of which answers are unchecked, helps | **Partial** | A | Not with a slow governor (28, 29); yes with a quick one (32: -20%, -15%) and in new domains (33: -24 to -27%) |
| 16 | Learning from its own record beats fixed assumptions about itself | **Unsupported** | A | 29 no; 32 better in one environment, worse in the other |
| 17 | The mechanisms are new | **Unsupported** | - | The literature search found each part in earlier work |
| 18 | It transfers *what it has learned* between domains | **Untested** | - | Only settings and mechanisms were carried over. Experiment 3's early evidence was mostly a confound |
| 19 | It is worth money to anyone | **Untested** | - | No customer, no costs, no live trial |
| 20 | It works when feedback is delayed or missing | **Partial** | A | Sparse and delayed scenarios in 21 to 32 for the older governors; late outcomes are put in order by the present manager, which has tests and no experiment |
| 21 | It orders fresh food better than simple rules | **Contradicted** | real sales records, replayed | [48](../../experiments/exp48_fresh_food/RESULTS.md): +6.1% [+5.7, +6.5] cost against a fading average, 179 unopened stores; cheaper in 1% of them. One retailer, assumed prices |

## DAL, after experiment 45

Our rebuild was too weak in experiments 42 to 44. These are the only statements that stand:

| arena | allowed | **withdrawn** |
|---|---|---|
| domains | -58% [-65, -52] against DAL as stated; -43% against our extension of it; -11% [-18, -5] against the extension in hindsight | -40% in hindsight |
| routes (42) | not worse | better (-36%); it is -25% [-47, -5], p = .07 |
| routes (43) | better in hindsight, -34% [-49, -19] | -40% in hindsight |
| RIPE Atlas (44) | not worse | better (-44%); it is -26% [-51, -2], p = .12 |

DAL is always "our rebuild". No code by its authors was found.

## Experiments 33 to 48 in detail (47 was not run)

`regret` is relative to random play (A) or to the best route's latency (B). n is the number of independent units.

| Exp. | Hypothesis tested | Rival | Data; seen before? | n | Main result | Verdict | Main limitation |
|---|---|---|---|---|---|---|---|
| 33 | governor and self-model transfer | LinUCB, resets | 3 synthetic domains; new | 24 seeds | self-model -24 to -27%; both together +28, +58, +113% against LinUCB | self-model yes, governor no | three domains |
| 34 | expecting drift closes the gap | LinUCB | generated domains; new | 40 seeds | -10% [-17, -1], p = .21; not worse in 4 of 6 kinds | **missed** its milestone | wide interval in "mixed" |
| 35 | doubting unchecked answers does | LinUCB | generated, 4 kinds new; new seeds | 120 seeds | -20% [-22, -18]; better in 8 of 10 kinds, not worse in all | held | adoption rule loosened from 34's, though 34's is met too; +14% where nothing changes |
| 36 | every part matters | parts removed; regression | 2 synthetic worlds; new | 40 seeds | see claims 7 and 8 | held | worlds built for it |
| 37 | holds on real data | LinUCB, moving average | AWS links, KuaiRand clicks; new to the methods | 20 and 10 blocks | links: -30% against the LinUCB named, **+49%** against another | held as worded, not claimed | the named rival was the weaker |
| 38 | repaired, on new routes | 3 LinUCBs | 4 AWS regions; new after day 10 | 18 blocks | -38, -34% (ns), upper limits +4, +9% | held narrowly, **not repeated in 42** | six pairs share links |
| 39 | picks AI models better | tuned LinUCB | RouterBench; new | 36,497 questions | steady +0.32 [-0.65, +1.55]; with simulated decline or price rise +2.44 [+1.80, +3.18] | no edge claimed | level with LinUCB in hindsight; change simulated |
| 40 | against rivals built for change | `learns`, ParetoBandit rebuilt | LLMRouterBench; new | 10 streams | +0.62 [+0.19, +1.08], +0.59 [+0.32, +0.87] | held | 2.2 points behind the best single model |
| 41 | against testing first | commit, retest, `learns` | R2-Bench, EmbedLLM; new | up to 17 streams | claim 12 | **not shown**; routing dropped as a product | call costs estimated |
| 42 | against published code | GLR-klUCB, DAL, LinUCB | 4 new AWS regions; 60 seeds | 18 blocks, 60 seeds | LinUCB on routes -14% [-57, +40], +2% [-37, +59] | rivals beaten, LinUCB not | most of the lead was tuning |
| 43 | the lock-out is repaired | 3 LinUCBs, before the repair | 4 other AWS regions; new | 18 blocks, 40 seeds | claims 1, 2 | held | same provider and dates; third set of routes |
| 44 | holds beyond AWS | 6 rivals, 3 tuned here | RIPE Atlas, 65 pairs; new | 18 groups | claims 1 to 4; repair itself -55% [-164, +12], ns | held but for H3 | latency again; one 0.33 ms pair weighs much |
| 45 | none: a correction | DAL as stated | as 42 to 44; **reused** | as there | above | claims withdrawn | still a rebuild |
| 46 | rivals exploring at random | two randomised LinUCBs | simulation: new seeds; networks: **reused** | 60 seeds, 18, 18 | [audit](experiment46-independent-audit.md) | held | reused data cannot confirm |
| 48 | orders better than the best simple rule | LinUCB, discount 0.8 | FreshRetailNet sales; new | 179 stores | cost +6.1% [+5.7, +6.5]; cheaper in 1% of stores | **failed, as expected** | one retailer, assumed prices, days without a sell-out |

## Experiments 21 to 32: the governors, in our first simulator (type A)

Family of environments: one scalar state, six fixed actions, linear or nonlinear effects. All were superseded by the manager of experiments 34 to 43 for new work, and none is evidence about the real world.

| Exp. | Question | n | Result | Class |
|---|---|---|---|---|
| 21 | competing models against hard resets | 20 seeds | against a calibrated reset 6 better, 2 worse, 12 inconclusive | Partial |
| 22 | pay to look by value of information? | 20 | never significantly worse than other ways of looking; never looking is best when little changes | Partial |
| 23 | structure and governance interact | 20 | interaction -6041 [-8998, -3049], p = .004; neither alone significant | Partial (one experiment) |
| 24 | noise or a broken model? | 20 new | -73 to -94% regret in bursts, p = .0012 | Strong |
| 25 | learn when to look | 20 new | mean loss -51 and -35% against the old policy; the motivating mechanism made **no** difference | Partial |
| 26 | only one action changes | 20 | lower in 6 of 6, significant in 3 | Partial |
| 27 | revise only what changed; price it | 30 | significant in 4 of 6; price helps in 3 of 4 | Partial |
| 28 | narrow self-model | 30 | not adopted: the three targeted failures did not improve | Unsupported |
| 29 | self-model learned over a long life | 16 | no gain; told its exact errors it did worse | Contradicted, for that governor |
| 30 | revise each action separately | 30 and 16 | -49, -35%; better in 18 of 24, worse in none | Strong at home, reversed away (33) |
| 31 | learn how the world changes | 24 and 30 | works over long lives; costs 9% in short linear runs | Partial |
| 32 | self-model on the quick governor | 24 and 30 | -20, -15% | Partial |

## Experiments 1 to 20: foundations (type A)

No planned-beforehand record, mostly no intervals, 10 to 50 seeds each. They were rerun during the audit before phase 7 (`docs/audit-phase7-8.md`); a few tables there had no script and could not be. Usable as checks that components do what the textbook
says, not as evidence for the architecture.

| Exp. | Finding | Class |
|---|---|---|
| 1 | known reference frames beat flat and opaque baselines, within a noise range; fails on a frame it was not told about | Partial |
| 2 | the original `sensitivity()` carried no signal; replaced | Contradicted, then fixed |
| 3 | rules transfer to an analogous domain | Partial at most: most of the margin was a confound |
| 4 | an unknown frame can be found from data (0.70 to 0.91 accuracy) | Partial |
| 5 | CUSUM detects regime changes once calibrated | Partial |
| 6, 7, 8, 9, 10 | backdoor, counterfactuals, PC discovery, IV and front-door behave as theory says, including where they should fail | Strong as checks of known theory |
| 11, 15 | modelling transitions beats direct values; a right nonlinear form beats a linear one when nonlinearity is strong | Partial |
| 12, 14 | planning ahead has a real, modest gain; beam search is cheaper and can mislead | Partial |
| 13, 19 | reset after detection helps after severe changes only | Partial |
| 16, 18, 20 | errors compound over planned steps, and grow with noise | Partial, the cause confirmed by 20 |
| 17 | the simulator recovers 16's finding | A check, not a finding |

## Statements we must not make

- "Beats DAL on real data", in any form but the table above.
- "Beats LinUCB" without saying on what data and with whose settings.
- "Validated in the real world." Two network data sets were replayed. Nothing was deployed.
- "General", "transferable intelligence", or anything of the kind, from routes or simulations.
- "A 60% improvement", without the fraction of a millisecond next to it.
- "Pre-registered." Say "committed before the test".

## Changes to this ledger

- 30 December 2026: first version. It replaces the scattered summaries where they differ.
- 30 December 2026: experiment 48 added as claim 21 and in the table of details. This note was missing.
- 30 December 2026, Milestone 12: claims 20 and 21 put in order; the row for 48 had cells in the wrong columns; heading corrected. No class or number changed.
- 30 December 2026, Milestone 12: the real-network comparisons were rerun and repeated. Intervals of the *ratio* of regrets were added to the paper ([table](../milestone12/audit/rerun_units.txt)). They exclude zero in the same comparisons. By them, experiment 38's "not worse" against LinUCB 0.998 would have failed narrowly: upper limit +12%, not +9%. No class changes, since that result was already recorded as not repeated.
