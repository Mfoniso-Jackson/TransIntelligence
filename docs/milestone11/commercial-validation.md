# Commercial validation

30 December 2026. **No customer has been spoken to.** Scores are judgements. Facts from outside carry their source; most were read as search excerpts, not in full.

## Where the evidence stands

Nothing built here has a demonstrated commercial advantage. The clearest real result is worth a fraction of a millisecond. Choosing AI models was dropped as a product after experiment 41. The screening for ordering suggests that our manager will not beat simple rules there either.

## Five areas

| | Infrastructure | Resource allocation: fresh-food ordering | Predictive maintenance | Scheduling | Enterprise decisions |
|---|---|---|---|---|---|
| Problem | slow or costly paths, idle capacity | waste and empty shelves, every day | stops that were not planned | waiting, overtime | choices that go stale unnoticed |
| Buyer | platform or network lead | head of fresh or supply chain, at chains too small for the large suites | plant or fleet manager | operations manager | whoever owns the decision |
| Alternatives | measuring all paths; provider tools | Afresh, RELEX, Shelf Engine; spreadsheets | equipment makers, large suites | solvers, existing planners | analysts, A/B tests |
| Outcome to measure | latency, cost | units wasted and missed | hours lost | waiting, overtime | value per decision |
| Data | easy to log | sales, orders, sell-outs: most tills have them | failures are rare, repairs hide outcomes | logs exist | scattered |
| Integration | medium | **low for an audit** of past orders; high for live orders | high | high | varies |
| Rules and safety | low | food safety; low for advice | can be safety-critical | working-time law | depends |
| Pilot | feasible | **feasible offline**, on past records | slow: few failures | needs a simulator | unclear |

## Ranking

1 poor, 5 good. The five criteria weigh the same.

| | real data | cost of problem | improvement can be shown | speed to pilot | will pay | sum of 25 |
|---|---|---|---|---|---|---|
| **Fresh-food ordering** | 5 | 4 | 5 | 4 | 3 | **21** |
| Infrastructure | 4 | 2 | 5 | 4 | 2 | 17 |
| Predictive maintenance | 3 | 5 | 2 | 1 | 4 | 15 |
| Scheduling | 3 | 4 | 2 | 2 | 3 | 14 |
| Enterprise decisions | 2 | 3 | 2 | 3 | 3 | 13 |

First place stands if any one criterion is dropped. In the earlier blueprint "enterprise decisions" led with 72 of 100, mostly on the strength of choosing AI models, which experiment 41 has since ruled out.

**What supports it.** A case study of the Pacific Coast Food Waste Commitment with two retailers reports 14.8% less food waste per store with AI ordering. It was run by advocates of the approach and is not an independent audit. Shops already pay for such tools, so the problem is real.
**What speaks against.** For the same reason, the market is taken. We have no better forecast than theirs, and no evidence of one.

## One narrow application to test

**An audit of past orders for small fresh-food chains and bakeries:** from their own records, how much did waste and empty shelves cost, how much of that would a simple rule have saved, and is anything smarter worth paying for?

- It needs an export, no integration, and changes nothing in the shop.
- It rests on what the project does well: measuring honestly whether adaptation pays, with a placebo.
- "A simple rule is enough" is a valid and sellable answer. It does not depend on our manager winning.
- From the screening, a pitfall worth checking first: treating sales as demand cost 147% more in replay. *How many real shops do this is unknown.*

**It may be a service rather than a company.** An audit is bought once.

## To learn before building anything

| Assumption | Test | Stop if |
|---|---|---|
| Small chains order by hand or by naive rules | ten conversations | most already use a good tool |
| They will share records | ask for one export | none of ten will |
| They would pay | a price named in the conversation | none would pay for the audit |
| The saving is worth it | audit one data set for free | under 1% of fresh sales |

These conversations are the user's to have. No code is needed for them, and **no platform should be built**.
