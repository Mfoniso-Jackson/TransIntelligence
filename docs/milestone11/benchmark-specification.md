# Benchmark specification: ordering fresh food

30 December 2026. **For review. No method has been run on it.** Screening results are in the [proposal](research-proposal.md).

> **Amended before any held-out store was opened**, after work on development stores: five changes, listed at the top of
> [`run.py`](../../experiments/exp48_fresh_food/run.py). The text below is as first written.

## Choice of domain

| | Inventory: fresh food | Predictive maintenance | Operational scheduling |
|---|---|---|---|
| Data | FreshRetailNet-LT (Hugging Face): 7.9 million store-product-days, 1,057 stores, 576 products, June 2023 to July 2025 | Backblaze Drive Stats: daily disk readings and failures since 2013 | cluster logs: LANL Mustang, Google 2011, Parallel Workloads Archive |
| Licence | CC BY 4.0 | free with citation; may not be resold | varies |
| Time stamps | daily, with hourly sell-outs | daily | per job |
| Consequence measurable? | yes: missed and wasted units | partly: cost of a failure is not in the data | waiting time |
| Delayed or partial feedback | yes: demand is hidden after a sell-out | strong: a disk that was replaced never shows whether it would have failed | yes |
| Does the best action change? | **yes, shown** (26% against 3% for shuffled days) | by disk model, slowly; not checked | with the load; not checked |
| What would have happened otherwise? | **computable**, if demand does not depend on the order | not for replaced disks | only in a simulator of the queue |
| Would a customer care? | yes; vendors already sell this | yes | mostly for large operators |

**Recommended: inventory.** It is the only one where the outcome of *every* choice can be computed from the record, so methods can be compared without a simulator of ours. Ease of download was not the reason; Drive Stats is as easy.

It is not routing in disguise: errors in the two directions have different prices, information depends on the order, context matters, and the choices are ordered.

## The decision

One product in one store. Each morning, order for the day; what is left at closing is thrown away.

| Element | Definition |
|---|---|
| State | the method's own past orders, sales and sell-outs; weekday, price (as discount), holiday, all known in the morning. Weather only as a labelled extra, since the record holds the actual weather and not a forecast |
| Action | track A: 12 quantities, evenly spaced on a log scale from 0.25 to 4 times the warm-up mean. Track B: any quantity |
| Reward | min(demand, order) − (1 − r) × order, in units of the selling price: **profit, which a shop can see**. Its shortfall from ideal is r × missed + (1 − r) × leftover |
| Price ratio r | 0.7 is primary; 0.5 and 0.9 secondary. **Assumed:** the data hold no costs |
| Observation | sales, and whether it sold out. Never the missed demand |
| Hidden | demand after a sell-out; local events; competitors |
| Feedback | same evening. What sales reveal about other orders is given to **every** method: all smaller orders always, all larger ones if nothing sold out |
| Change | as it happened: seasons, prices, trends, new products. Nothing is inserted |
| Operational cost | ordering is free in track A. In track B compute time, parameters fitted and data used are reported, and a price per change of rule of 0, 1 and 5% of a day's sales is applied |
| Safety | replay only. In use: order limits, and a person for orders beyond them |
| Horizon | from day 29 to the end, at most 600 complete days |

## Observed and estimated

- **Observed:** demand on days without a sell-out. The primary analysis uses only these, joined into one sequence.
- **What that costs.** 48.6% of days in the screening stores have a sell-out, far more than the card's "about 20%". They are the busier days. Results therefore hold for quieter days and somewhat smoother demand.
- **Bounded:** on sell-out days, an order no larger than recorded sales has an exact outcome. For larger ones only bounds exist.
- **Secondary analysis, labelled as an estimate:** all days, with the missing hours filled from the product's hourly profile. If the order of methods differs from the primary analysis, **neither may be claimed**.
- **Assumption behind every counterfactual:** demand does not depend on how much was ordered. Full shelves may sell more. This cannot be checked here. No causal claim is made about prices.
- **Not modelled:** goods that last several days, delivery times, minimum orders.

## Methods

| # | Method | Track | Note |
|---|---|---|---|
| 1 | Best fixed order, from the warm-up; and in hindsight | A | reference |
| 2 | Random | A | floor |
| 3 | Discounted LinUCB, three settings; and with context | A | as in 43 |
| 4 | Sliding-window LinUCB | A | |
| 5 | Published change detection: DAL as stated; and the detect-and-restart newsvendor of Chen, Lyu, Yuan and Zhou (arXiv 2509.18709), **if it can be built faithfully after reading it in full** | A, B | authors' code to be looked for |
| 6 | `DriftingModelManager` | A | with context where LinUCB has it |
| 7 | the same with `BoundedRechecks`: the frozen `floored` | A | **ours** |
| 8 | `AdaptiveModelGovernor` | A | expected to be slow: one model for all orders |
| 9 | Model-free: running average per order with a fixed step | A | |
| 10 | `AdaptiveAgent` | none | **not applicable.** Nothing carries over between days, so there is nothing to plan. It would need goods that keep |
| 11 | **Moving quantile**: the order that covered r of the last w days, w chosen on development | A (rounded), B | the simplest good practice |
| 12 | **One step up if sold out, else down** | A (rounded), B | uses one bit a day |
| 13 | **Regression on price and weekday**, one for all products, fitted on development stores | B | knows other stores, hence only B |

11 to 13 are ours to add, because leaving out simple practice misled us in experiments 21 to 32 and again in 39 and 40.

**Why track A is a clean test.** On this grid, method 11 picks the order with the best average profit over the last w days. Ours does the same with a *learned* memory. The comparison is learned against fixed memory, with all else equal.

## Hypotheses, fixed now

**Primary (H1).** At r = 0.7 in track A, `floored` costs less than the best of methods 3, 4, 9, 11 and 12, *the best being chosen on development stores*. Shown if the 95% interval of the paired difference is below zero.
**It matters only if the difference is at least 5%**, about 0.75% of sales value.

**Secondary.** H2: `floored` is not worse than that rival (upper limit under 5%). H3: the headroom prediction: on held-out stores, hindsight switching among memory lengths gains no more than its placebo. H4: method 13 costs less than every method that lacks its information.

**What we expect:** H1 fails, H2 is open, H3 and H4 hold.

## Measures

Primary: cost, as % of the product's mean demand, averaged over days, products, then stores. Also: waste and missed units separately; cost in the quartiles of 28-day blocks by how much demand moved; days to recover after the largest shifts (found with full hindsight, the same for all
methods); changes of order when demand did not move (false adaptation) and no change when it did (missed); error and calibration of the predicted profit; cost of information (orders above the method's own best guess); time per decision.

## Data split

By store, by a hash of its number (`fresh_retail_split.py`), done before looking.

| part | stores | state |
|---|---|---|
| screening | 123 | looked at |
| development | 299 | not looked at; every setting is chosen here |
| held out | 635 | not looked at |

Experiment 48 uses 200 held-out stores drawn by hash, with up to three products each. **The other 435 stay closed** for experiment 49 and a repeat. All stores share the same dates and one company, so "held out" means new stores, not a new period or market.

## Size and statistics

- **Unit:** the store. Products are averaged within it.
- **Sample size.** In screening, the difference between two rules varied between stores by 2 to 10% of the cost. For 90% power to see 5% at a two-sided 1% level: (3.857 × 10.2 / 5)² = 62 stores in the worst case. Stores of one city share weather and holidays; allowing for three times the variance gives 186, hence **200**.
- **Test:** sign-flip permutation on store means; paired bootstrap intervals; a t interval beside them. Holm over H1, H2 and H4. H3 is reported with its interval.
- **Robustness:** the same with the 18 cities as units; leaving out each city; r = 0.5 and 0.9; rivals with their best settings in hindsight.
- **Exclusions, fixed now:** products with under 200 complete days or no sales in the warm-up. Stores with no such product (15 of 123 in screening). Nothing is excluded after results are seen.
- **Stopping:** one run. If a bug is found, it is fixed, everything is rerun on the same stores, and both results are reported.
- **Freeze:** settings, code and this file committed before any held-out store is read. `floored` keeps its configuration; only its unit scaling is set by the warm-up.

## What follows

| Result | Decision |
|---|---|
| H1 shown, at least 5% | repeat on the closed stores, then look for a pilot |
| H2 but not H1 | our manager is an alternative without advantage here; go on to experiment 49 with the simple rules |
| neither | **do not use it for ordering**, and say so in the paper |

## Limits

One retailer; normalised units; assumed prices; quieter days only; one-day life for everything. According to a search excerpt, a 2026 paper already uses this data for ordering (Hong, Huang and Li, arXiv 2610.32584; its abstract mentions only "a real case study"), so the benchmark itself is not new. The
data set's own report is not yet published, and its authors are not named.
