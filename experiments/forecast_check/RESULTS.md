# Forecast check: a tool against a simple average

Made as the example for the testing service ([note 21](../../docs/milestone12/desk-research-testing.md)). It is not a numbered experiment and says nothing about our manager, which was not run. The reader's version is [`docs/offer/sample-report.pdf`](../../docs/offer/sample-report.pdf).

**Verdict by the rule fixed beforehand: no clear difference, keep the cheaper one.** 161 shops, 8,533 shop-days, units wrong as % of units sold.

| Method | error | against the simple average | better in |
|---|---|---|---|
| **average of 7 days, weekday** | 30.7 | | |
| Prophet 1.6.0, tuned, knows prices and holidays | 31.1 | +1.5% [-1.1, +4.3] | 45% of shops |
| AutoETS (statsforecast 2.1.1) | 31.8 | +3.7% [+1.8, +5.7] | 37% |
| average of 28 days | 32.6 | +6.2% [+3.8, +8.6] | 32% |
| same day last week | 37.4 | +22.1% [+19.7, +24.5] | 3% |
| Prophet as installed | 38.7 | +26.3% [+21.6, +31.3] | 16% |

Only the first comparison was the main question. The others are side questions, without correction for their number. Without the eight most extreme shops at each end (looked at afterwards) the two Prophet figures are +1.3% and +24.6%.

## Record

- Settings were chosen on 154 development shops ([`output/choose.txt`](output/choose.txt)). Methods, settings and rule are in commit `6d7de8f`, made before the test shops were scored. That is our own record, not an outside registration.
- **Prophet was first set up badly.** In a first round its best set-up had an error of 35.7% on the development shops; five more set-ups brought it to 31.4%. Two of the first round (flexibility 0.05, additive 40.2% and multiplicative 40.3%) are no longer in `choose.txt`, because the second round replaced them.
- The test shops are those that experiment 48 opened, so their sales had been used before, though not with a forecasting tool. The 435 closed stores stay closed.

## Limits

- One retailer, one product for each shop, goods that change from week to week. Days with a sell-out are left out, and they tend to be the busy ones.
- The tuned tool was told next week's prices and holidays, which helps it. The average was not. Price did not improve the average on the development shops.
- The simple average forecast 4.8% too much in total, the tuned tool 1.7%. In `run.txt` the average also costs less at our assumed prices, but this forecast error in the cheap direction explains part of that, so we do not claim it.

## Reproduce

In an environment with `prophet==1.6.0 statsforecast==2.1.1 pyarrow`, with `train.parquet` from [FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT) (Dingdong-Inc, CC BY 4.0):

```
python experiments/forecast_check/data.py train.parquet test.npz test
OMP_NUM_THREADS=1 python experiments/forecast_check/run.py test.npz      # 2.5 minutes on four cores
python experiments/forecast_check/report.py docs/offer/sample-report.html
```
