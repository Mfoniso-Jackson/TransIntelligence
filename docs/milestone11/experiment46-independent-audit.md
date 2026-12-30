# Audit of experiment 46: randomised rivals

30 December 2026. Pull request #23, commit `3d3cfd7`.

**How independent is this?** Partly. The auditor is the AI assistant that wrote the experiment. The formulas and statistics below were written again from their definitions, and the run was repeated from a clean copy. A person from outside has not looked at it.

## Verdict

**The conclusion stands: randomised exploration does not take the manager's lead away in these settings.** One real flaw was found, by an automated reviewer and not by us, and repaired. It changed no conclusion. Three numbers should be read more carefully.

**Recommendation: merge #23**, with the correction it now carries. The decision is the user's.

## Reproduction

1. Clone the repository from GitHub into an empty folder, check out `3d3cfd7`, and make a new environment (Python 3.13, numpy 2.6.0, pytest 9.2.0).
2. `python -m pytest -q`: 563 passed, 4 skipped for want of other authors' packages.
3. `run.py` for each of the five arenas, compared with the committed output by `diff`.

| arena | output |
|---|---|
| domains | **identical** |
| with a state | **identical** |
| RIPE Atlas (44) | **identical** |
| routes (43) | **identical** |
| routes (42) | **identical** |

The five runs took about 85 minutes on four cores, partly shared with other work. The settings were taken as committed; the calibration was not rerun.

The network data were fetched earlier and not again, so the download step is not covered.

## Implementation

Scripts: [check46.py](audit/check46.py), [check4344.py](audit/check4344.py).

| # | Question | Answer |
|---|---|---|
| 1 | Are both rivals right? | **Yes.** Estimate, standard error and noise level agree with direct matrix formulas to 3 × 10⁻¹⁵, for two settings over 400 steps with context. `own` draws one number per action, `shared` one for all, scaled by each action's error |
| 2 | Are the distributions suitable? | **Yes.** 20,000 draws have the intended mean, spread, and correlation between actions (0 and 1). Gaussian, as in the methods described. Actions share no parameters, so a draw per action is Thompson sampling proper |
| 3 | Is the noise level comparable? | **Yes.** The same estimate for optimistic and randomised LinUCB. The manager estimates its own, per action |
| 4 | Is the tuning fair? | **Mostly, and it favours the rivals.** Twenty settings per arena for each kind of rival; ours has one configuration for all. But for RIPE Atlas the settings came from 16 pairs and did badly in the test: there the "tuned beforehand" column flatters us, and the hindsight column should be quoted |
| 5 | Same information? | **Yes.** Same warm-up, scaling, outcomes and functional form. The manager is told the length of the run and the rivals are not, but it uses it only in the last 20 steps |
| 6 | Seeds and leakage | Simulation seeds 1800 to 1859 are new. **The random draws were flawed**, see below. The networks are reused, as the write-up says, and the manager was repaired after seeing routes (42) |

### The flaw

Every rival drew the same sequence of random numbers in every world. Results could then depend on that one sequence, and the intervals did not include it. The repair (`replicates.py`) gives each world its own draws and repeats each rival five times.

| arena | `own`, tuned | `shared`, tuned | `own`, hindsight | `shared`, hindsight |
|---|---|---|---|---|
| domains | -21% (was -21) | -24% (-24) | -18% | -19% |
| with a state | - | -24% (-24) | -22% | -23% |
| routes (43) | -65% (-66) | -44% (-45) | -42% | -41% |
| RIPE Atlas (44) | -60% (-61) | -75% (-75) | -36% | -44% |
| routes (42) | -46% (-41) | -29% (-33) | -20%, p = .02 | -30% |

(With a state, the setting tuned beforehand for `own` is also the best in hindsight.) Every replicate keeps the sign, and moves the difference by at most 6 points. Verdicts were tested on the average of the five, not on each.

On routes (43) the old hindsight best for the randomised rivals, 0.217, was partly a lucky sequence: with fresh draws it is 0.246. The lead there grows from 34% to about 41%.

The settings called "hindsight" were picked with the old draws and not picked again.

## Statistics

7. **Reproducible evaluation?** Yes, but only averages had been saved. The score of every unit is now in `output/units_*.json`.
8. **Right tests and intervals?** The sign-flip test and bootstrap are implemented correctly. **With 18 units the percentile bootstrap is somewhat narrow**, and Atlas is skewed by one pair of servers 0.33 ms apart.
9. **Holm?** Suitable: it needs no independence. The families are the lines printed together. The hindsight lines form their own family and are descriptive.
10. **Robust to single units?** Yes. Leaving out any one leaves every sign unchanged.

The same comparisons under other tests (not corrected; replicates averaged):

| | difference | bias-corrected interval | t | Wilcoxon | sign flips | leaving one out |
|---|---|---|---|---|---|---|
| domains, all four | -18 to -24% | all below -12% | < .0001 | < .0001 | < .0001 | -24 to -17% |
| with a state, all three | -22 to -24% | all below -20% | < .0001 | < .0001 | < .0001 | -24 to -22% |
| routes (43), `own` tuned | -65% | [-103, -39] | .001 | < .0001 | < .0001 | -66 to -62% |
| routes (43), `shared` tuned | -44% | [-65, -32] | .0001 | < .0001 | < .0001 | -45 to -41% |
| Atlas, `own` tuned | -60% | [-146, -24] | **.041** | .0004 | .0002 | -67 to -56% |
| Atlas, `shared` tuned | -75% | [-225, -27] | **.077** | < .0001 | < .0001 | -76 to -72% |
| Atlas, `own` hindsight | -36% | [-54, -22] | .0004 | .0004 | .0003 | -53 to -33% |
| Atlas, `shared` hindsight | -44% | [-74, -25] | .002 | .0002 | .0002 | -58 to -39% |
| routes (42), `own` hindsight | -20% | [-43, -8] | .040 | .021 | .016 | -24 to -13% |

The t-test is weak on Atlas because a few groups have very large differences. In 15 and 17 of 18 groups ours is ahead, so the direction is not in doubt; the **size** is.

### Beyond experiment 46: the main claim on real data

The ledger's first claim rests on experiments 43 and 44, so the same tests were run on them, against the three LinUCBs named there beforehand:

| | difference | bias-corrected interval | t | Wilcoxon | leaving one out |
|---|---|---|---|---|---|
| AWS routes (43), 0.99 | -70% | [-121, -41] | .002 | < .0001 | -71 to -66% |
| 0.995 | -68% | [-109, -38] | .002 | .0003 | -69 to -65% |
| 0.998 | -62% | [-133, -27] | .023 | .004 | -64 to -54% |
| RIPE Atlas (44), 0.99 | -42% | [-76, -25] | .003 | .0003 | -61 to -36% |
| 0.995 | -32% | [-49, -17] | .001 | .002 | -51 to -28% |
| 0.998 | -34% | [-55, -18] | .003 | .003 | -50 to -29% |

The averages reproduce those published (0.144 and 0.690). **The claim holds under every test.**

## How the pieces relate

- *Optimistic* and *randomised* LinUCB share everything but the choice: the first adds a margin to each estimate, the second a random amount of similar size.
- `DriftingModelManager` differs in the estimate: a bank of memories for each action, chosen by how well each predicts, where LinUCB has one fixed memory.
- `BoundedRechecks` differs in the choice: it retries for a stated reason, and within a budget.
- `floored` is the two together, frozen since experiment 43.

Experiment 46 varied only how the *rivals* choose. It does not show which of our two parts produces the lead.

## Discrepancies

1. The shared draws, above.
2. "Significant after correction" holds for the sign-flip test. For Atlas with tuned rivals, a t-test corrected in the same way would not agree.
3. "The gap is closed" in the write-up is too strong. It is closed for few actions and at most one number of context.

None changes a decision.

## Limits that remain

- Three of five arenas are reused. They can weaken earlier claims and **cannot confirm** them.
- Werge et al.'s own versions, with posterior-based widths, were not run.
- Many actions, many numbers of context: not tested. Choosing AI models: experiment 47 is paused, without a result.
