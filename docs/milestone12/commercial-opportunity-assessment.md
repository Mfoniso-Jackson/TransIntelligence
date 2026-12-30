# 12. Commercial opportunities

30 December 2026. **No customer has been spoken to; nothing here is validated.** Outside facts come mostly from search excerpts. Vendors' figures are marked.

## What our evidence allows us to say

- Ordering (48): our manager **lost** to a fading average by 6%.
- Choosing AI models (39 to 41): lead too small to sell. Dropped.
- Routes (43, 44): real, repeated, and worth 0.2 to 0.5 ms.
- No live use anywhere.

So **our method is not a product**. What might be sold is the way we test: does something cleverer beat a simple rule, on the customer's own records?

## Five areas

| | Network and infrastructure | Fresh-food ordering | Predictive maintenance | Scheduling | Enterprise decisions |
|---|---|---|---|---|---|
| Buyer | network or platform lead | owner, or head of fresh | plant or maintenance manager | operations manager | owner of the decision |
| Already sold | SD-WAN measures every tunnel continuously: [VMware](https://docs.vmware.com/en/VMware-SD-WAN/5.4/VMware-SD-WAN-Administration-Guide/GUID-BEDE8CBD-D55B-4AB4-949C-E7CC35ADF034.html), [ThousandEyes](https://docs.thousandeyes.com/product-documentation/wan-insights/how-it-works/understanding-quality) | Afresh, RELEX, [Crisp with Shelf Engine](https://www.geekwire.com/2025/seattle-startup-shelf-engine-acquired-by-retail-data-company-crisp/); for bakeries [FoodTracks](https://lowinfood.eu/2024/09/30/reducing-bakery-returns-and-increasing-sustainability-through-foodtracks-order-optimisation-software/index.html), [foodforecast](https://www.foodforecast.com/en/bakeries), [BakeOnyx](https://www.bakeonyx.ai/pricing) | many tools, [per user or per site](https://www.capterra.com/resources/maintenance-management-software-pricing-models/) | solvers, planners | 17 vendors in Gartner's first Magic Quadrant |
| Our evidence | small, real gain | our manager lost; tested on one retailer | none | none | none |
| Why we would lose | **if all paths are measured, the last hour's fastest beats us (37, 43)** | they have forecasts, integration, customers | failures are rare | needs a simulator | no defined problem |
| Shortest way to a test | logs | one export | long | long | unclear |

## Ranking

Judgement, 1 poor to 5 good. Changed from Milestone 11 where new facts came in.

| | data | cost of problem | can be shown | speed | will pay | sum | before |
|---|---|---|---|---|---|---|---|
| Fresh-food ordering, *as an audit* | 5 | 3 | 5 | 4 | 2 | **19** | 21 |
| Infrastructure | 4 | 2 | 4 | 3 | 1 | 14 | 17 |
| Predictive maintenance | 3 | 5 | 2 | 1 | 3 | 14 | 15 |
| Scheduling | 3 | 4 | 2 | 2 | 3 | 14 | 14 |
| Enterprise decisions | 2 | 3 | 2 | 3 | 2 | 12 | 13 |

**Why fresh food fell.** Tools for small bakeries start at about $24 to $66 a month, according to [one vendor's price list](https://www.bakeonyx.ai/pricing), forecasts included in dearer plans. And waste may be small: a [Swedish study](https://pub.epsilon.slu.se/id/document/20454168) reports about 4% of bakery products in shops, 12.6% where bakeries take bread back, and by one excerpt only some 1.5% in small bakeries. In a [pilot with three German bakeries](https://zenodo.org/records/14164425), software cut returns from 10 to 4%, 23 to 19% and 11 to 8%; the project reported this itself.

**The better first customer is a bakery with 5 to 40 branches and returns**, not a single shop: more waste, records from every branch, one buyer.

## Is it worth it? A sum to test, not a forecast

A chain with 2 million in yearly fresh sales and 8% unsold at a cost of 40% of price loses 64,000 a year. Saving a fifth of that is about 13,000. An audit at 2,000 to 4,000 could pay for itself; one shop with 200,000 in sales could save about 1,300, so it could not. **All of these inputs are assumptions.**

**Verdict: Investigate, by talking to people. Build nothing.**
