# Research proposal

30 December 2026. **For review. Nothing here is implemented.**

## The question

The brief asks whether an adaptive system can notice that its assumptions fail, judge whether adapting is worth it, and keep an advantage in different real problems. Forty-six experiments point to the middle part as the one that decides the rest:

> **Can one tell beforehand, from a short record, whether adapting will pay?**

**Why this one.** [E: evidence, P: proposal, H: hypothesis to test]
- [E] Our lead on real routes comes from the pairs where the best route changes. Where it does not, a long memory beat ours in 29 of 30 pairs (44).
- [E] For AI models with nothing made to change, testing once was nearly enough (41).
- [E] In fresh-food ordering, switching between sensible rules has nothing to offer (below).
- [H] So the useful skill is not a better way to adapt, but knowing where to bother. Nobody using our methods can tell today.

## What the screening showed

FreshRetailNet-LT, 123 screening stores; 817 to 935 products with long enough records; a missed sale costs 70 against 30 for a leftover. Scripts and outputs: `experiments/real_data_screening/fresh_retail*`. Exploratory: these stores are now used.

| | cost, % of mean demand |
|---|---|
| order what covered 70% of the last 7 days | 15.3 |
| the same over 28 days; over 112 days | 16.7; 20.8 |
| best fixed quantity, in hindsight | 19.9 |

1. **Demand changes a great deal.** The best quantity for each 28 days beats the best fixed one by 26% in the median product; with days shuffled, by 3%.
2. **A seven-day memory already follows it.** The best of five memory lengths, picked in hindsight for every 28 days, gains 5.9%. Luck alone would show 11%. **There is no sign of anything to gain by switching.**
3. **Knowing more helps where switching does not.** A plain regression on price and weekday, fitted once on earlier dates, costs 8.4% less than the seven-day rule on later dates, and less in 97% of stores. Switching between the two: again nothing beyond luck, and a feasible version costs 1.8% more.
4. **One false assumption is ruinous, and easy to see.** A shop sees sales, not demand. Taking one for the other costs **147% more**, because each sold-out day lowers the next order. A rule that only looks at "sold out or not" costs 3% more than knowing demand.

So this is a real problem with real change, in which our kind of adaptation is likely to add little. **That makes it a good test and a poor showcase.**

## The central hypothesis of the brief

> An adaptive manager that monitors both environmental change and the reliability of its own assumptions achieves better long-term utility than one that monitors prediction error alone.

[H] Point 2 says that in normal operation there is almost nothing for such a monitor to win on this data. Point 4 says that some assumption failures are very costly. The hypothesis can therefore only hold where assumptions *break*, and
then a simple check may do as well. We propose to **specify the monitor now and not build it** until experiment 49 finds a place with something to win.

## Specification of the monitor (not to be built yet)

**Setting.** At step t the manager serves a forecast F_t of what matters (demand, latency), picks an action a_t, and sees o_t, perhaps only a bound. Its assumptions are listed as statements that can fail: *the forecast is calibrated*;
*the drift rate is within the bank's range*; *what I see is what happened*; *errors have the assumed tails*.

**Four signals.**

| Signal | Definition | Speaks of |
|---|---|---|
| Calibration at the point that decides | I_t = 1 if the outcome fell below the quantile r that the order aims at. If the forecast is right, E[I_t given the past] = r. **Seen even when demand is cut off by a sell-out** | is the decision-relevant part of the forecast right? |
| Betting against calibration | W_t = W_(t-1) (1 + b_t (I_t - r)), with b_t chosen before t and small enough to keep W positive. While the forecast is right W is a martingale, so it exceeds 1/α with probability at most α, whenever one looks (Ville) | false alarms are bounded without choosing a sample size |
| Disagreement | spread of the bank's predictions, weighted by their recent score, relative to their claimed errors | is another model of ours better? |
| Nothing fits | W rises for **every** model in the bank, the fastest included | a failure that no re-weighting repairs: an unmodelled cause |

For an alarm that restarts, sums of such processes begun at each step give known false-alarm rates (Shin, Ramdas and Rinaldo 2022, abstract read).

**What it may do, and when.** For action k with price c_k over the remaining useful life H:

  value(k) = P(failure given the signals) × H × (loss now − loss under k) − c_k

| Action | When |
|---|---|
| continue | no other value is positive |
| gather evidence | the best action would change with the answer, and the expected change is worth more than the asking (the present value-of-information rule) |
| switch model | disagreement high, and one model's W stays low |
| explore more | which action is best is uncertain, the forecasts themselves calibrated |
| fall back to the simple rule | nothing fits |
| abstain: ask a person | the loss in the worst 5% exceeds a limit given beforehand, or an irreversible action |

**False alarms** have a price: c_k plus the loss of leaving a good model. α is set so that expected false alarms over H cost less than the smallest failure worth catching.

**Where it would live.** An `AssumptionMonitor` beside `BeliefMonitor`, wrapping any `ModelManager`, as `BoundedRechecks` wraps an investigator. `reliable()` already exists in the protocol. The present `diagnostics.py` raises alarms without
bounded error rates and serves only the old governor; the new signals would replace its alarm step.

**Novelty: probably little.** Reverting to a safe policy on evidence of misspecification is Krishnamurthy, Hadad and Athey (ICML 2021, abstract read). Steering a quantile by its hit rate is close to adaptive conformal inference (Gibbs and Candès 2021, title only). Both must be read in full first.

### The experiment that could refute it

On real demand, with failures inserted at times unknown to the methods: a price change that is not announced, sales recorded twice, sold-out days not flagged; and stretches with none.

Same forecasts for all; only the watching differs: (1) none; (2) prediction error alone; (3) assumptions alone; (4) both; (5) **alarms at random times, as many as (4) raises**; (6) **the simple rule always**.

**The hypothesis is refuted if** (4) does not cost at least 3% less than (2), with the 95% interval below zero; or if (5) or (6) does as well as (4); or if (4) costs over 1% more than (1) where nothing is inserted.

[H] We expect (6) to be hard to beat.

## The programme

| | Question | RQ | Status |
|---|---|---|---|
| **48** | Does anything of ours order fresh food better than simple rules? And does the headroom measured beforehand predict the answer? | 2, 3, 5 | **[fully specified](benchmark-specification.md)** |
| **49** | Can headroom, measured on a short record, tell where adapting pays, across retail, routes and AI models? | 2 | outlined below |
| 50 | The monitor's refutation test | 1 | only if 49 finds places with something to win, or the user wants the negative result |
| - | Self-evaluation (RQ6), delayed feedback (RQ4) | 4, 6 | later |

### Experiment 49 in outline

**Headroom** of a set of rules on a record: the gain of the best rule per block in hindsight, minus the same with block differences destroyed (the placebo above), minus the price of switching. *Hypothesis:* choosing "adapt" or "leave alone"
for each unit by its headroom on the first part of its record costs no more than 1% above the better of always and never adapting **in each of three domains**, and less than either over all. *Falsified* if a constant choice
does as well over all. *Data:* the held-out stores; RIPE Atlas servers not used so far; CALM's Paris, Seoul and Sydney. *Negative control:* records with the blocks shuffled must say "leave alone".
Development on data already used (43, 44, screening stores).

[P] If it holds, this is the most defensible contribution in sight: small, useful to anyone, independent of our manager, and not known to us from the literature. **That last point needs its own search before any claim.**

## Risks

- 48 will probably not favour us. It is worth running because it is the first test with prices on both kinds of error, and because its forecast is on record here.
- Headroom may be too noisy to measure on short records. Then 49 fails, which is also worth knowing.
- One retailer, one country, two years.
