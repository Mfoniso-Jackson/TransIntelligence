# 7. Can adaptation headroom be measured, and is there enough of it?

Experiment 49 as proposed: headroom = gain from the best rule per block in hindsight, minus the same gain after a placebo (signs of daily differences flipped), minus the price of switching. **Answer: the measure is wrong as it stands, a better one exists, and the data we have leave little to win.** No new experiment was run. The numbers below are arithmetic or come from saved outputs.

## Why the formula fails

Take two rules. In a block, their mean difference *D* is normal with mean *d* and spread *s*, in blocks of *n* = 28 days. Choosing the better per block beats the better rule overall by

  gain = s · φ(d/s) − d · Φ(−d/s)

The placebo makes the rules equal on average, so its gain is about √(s² + d²/n) · φ(0), the *largest* luck can give.

| d/s | gain over the better rule | placebo | "headroom" against the better rule | "headroom" if the worse rule is the one in use |
|---|---|---|---|---|
| 0 | 0.399 | 0.399 | 0 | 0 |
| 0.5 | 0.198 | 0.401 | **-0.20** | +0.30 |
| 1 | 0.083 | 0.406 | **-0.32** | +0.68 |
| 2 | 0.008 | 0.426 | **-0.42** | +1.58 |

(in units of *s*; nothing changes over time in any row, so the true value of adapting is **zero** throughout)

- Against the better rule it goes negative although the truth is zero. Experiment 48's "gain beyond luck" of -5.3% is at least partly this fault.
- Against the rule in use it is positive although nobody needs to adapt: one should simply change rules once.

## The brief's eight questions

| | Answer |
|---|---|
| 1. Does it estimate future benefit? | No. It looks back and has a built-in bias |
| 2. Predictable change or noise? | Only roughly. A hindsight gain can be real and still not predictable |
| 3. Hindsight bias? | Yes. That is what the placebo was to remove, and it removes too much |
| 4. Record length? | Untested. Shorter blocks give luck more room by the formula above |
| 5. Without future outcomes? | Yes, by *replaying* a rule that uses only the past |
| 6. Better than simple selection? | No evidence. On the screening stores, hindsight choice per 28 days gained 5.9%, while the feasible version, following the cheapest rule of the last 28 days, was **0.9% worse** than one fixed memory |
| 7. Across domains? | Cannot be shown with three domains |
| 8. Known already? | Largely; see [novelty](experiment49-novelty-assessment.md) |

## Estimators to prefer

| Estimator | For | Against |
|---|---|---|
| **Replay out of sample**: adaptive rule against the best *single* rule, chosen on earlier data | honest, simple, carries the switching price | needs outcomes of options not taken, or logged probabilities |
| The same with an interval, and a switch only if the lower bound is above zero (Chandak et al.) | restraint is built in | short records rarely pass |
| Forecast of the later benefit with a quantile (Regol et al.) | published, takes costs | needs several past steps |
| Sequential test | can run while in use | bounds false alarms, not lost value |
| Placebo-adjusted hindsight | a rough warning | biased, as shown |

In all of them, **calibration** is the real test: does a predicted gain of 5% turn out as 5%?

## How much is there to win?

A chooser that knew the future, using scores already saved ([table](audit/selection_ceiling.txt)). It is a ceiling on used data: it can rule a layer out, never support one.

| Data | Best without choosing | Perfect "adapt or not" per unit |
|---|---|---|
| 179 shops (48) | adapting won in **179 of 179** | **0%** |
| 179 shops, choosing among all simple rules and memories | one memory for all | 0.4% |
| 65 RIPE Atlas pairs (44) | our manager; standing still won or drew in 36 | **13.6%** of regret, about 0.1% of latency |

So a real chooser would gain nothing in shops, and on routes less than a tenth of a percent of travel time. Language models have only simulated change, so they cannot settle it.

**Feasible as a study of evaluation. Not promising as the basis of a product.**
