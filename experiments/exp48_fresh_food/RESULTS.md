# Experiment 48: ordering fresh food

**Our manager lost.** In 179 real stores it cost 6.1% [5.7, 6.5] more than the best simple rival, a plain fading average, and was cheaper in 1% of them. By the rule
fixed beforehand it **is not to be used for ordering**. A quantile of recent sales, corrected for price, weekday and holiday, cost 9% less than that rival on days without a sell-out,
but the estimate for all days says the opposite, so this may not be claimed either.

## Hypotheses

Fixed in the [specification](../../docs/milestone11/benchmark-specification.md) and, with five amendments listed in [`run.py`](run.py), in commit `c9d2cb7`, before any held-out store was opened. The data reader refuses to open them otherwise.

| | Hypothesis | Expected | Result |
|---|---|---|---|
| **H1** | `floored` costs less than the best simple rival | fails | **not supported**: +6.1% [+5.7, +6.5], p < .0001 the wrong way |
| H2 | `floored` is less than 5% worse | fails | **not supported** |
| H3 | switching among memory lengths in hindsight gains nothing beyond luck | holds | **supported**, -5.3% [-6.0, -4.8], with a doubt noted below |
| H4 | the regression costs less than every method without price and weekday | holds | holds as tested, **not claimed**: reversed on all days |

## Background

First test of the manager on a decision that is not latency, clicks or AI models. Errors have different prices in the two directions, and what is learned depends on the order.

## Methodology

- **Decision:** each morning order one product for one store; leftovers are thrown away. Twelve orders from 0.25 to 4 times the mean of the 28-day warm-up. Cost: 0.7 per unit missed, 0.3 per unit left over, in % of mean demand. **These prices are assumed.**
- **Data:** FreshRetailNet-LT, CC BY 4.0. 200 stores drawn by hash from 635 unopened; 21 had no product with 200 complete days. 498 products, 164,716 days. 435 stores stay closed.
- **Only days without a sell-out**, since demand is unknown on the others. They are the quieter days.
- **What a rule sees:** units sold, and whether it sold out by its own order.
- **Settings** were chosen on 299 development stores: one of 7 for ours, one of 7 to 168 for the rivals.
- **Unit:** the store. Sign-flip tests, bootstrap intervals, a t interval beside them, Holm over H1 and H4.

**The guess.** After a sell-out nobody knows whether a larger order would have paid. Learners that kept to what is certain did about as badly as never changing the order, or worse. All did best assuming that a sold-out day would have sold 1.3 times the order.
With that, every order is judged every evening and nothing is left to explore. So the manager's rechecks play no part (`floored` and `doubting` are identical), and LinUCB is just a fading average. **This benchmark tests how methods forget, not how they explore.**

## Results

Cost in % of mean demand, mean over 179 stores.

| method | cost | | method | cost |
|---|---|---|---|---|
| regression, any quantity | **14.66** | | moving quantile, 7 days | 17.35 |
| step up or down, any quantity | 15.27 | | LinUCB as in experiment 43 | 19.58 |
| regression, on the grid | 15.70 | | best fixed order in hindsight | 20.38 |
| **LinUCB, discount 0.8 (H1's rival)** | **16.15** | | DAL, our rebuild | 21.57 |
| fixed step | 16.30 | | first 28 days, never changed | 26.02 |
| sliding window, 7 days | 16.53 | | detect and restart, tuned | 34.40 |
| step up or down, on the grid | 16.57 | | random | 44.88 |
| **`floored`** | **17.14** | | detect and restart, as stated | 89.43 |

**Robustness of H1's failure.** With the 17 cities as units +5.6% [+4.7, +6.2]; leaving out any city +5.9 to +6.2%; at price ratios 0.5 and 0.9 +12.8 and +6.7%; on all days, with demand on sold-out ones estimated, +5.8%. Other guesses, tried on the test data, made ours worse.

**H4 on all days.** There the regression cost 11.8% [7.6, 16.3] *more* than LinUCB. The specification says that if the two analyses disagree, neither counts.

**With price and weekday as context** (one product per store): manager 17.14, LinUCB 17.37, against 16.10 for LinUCB without. Learning twelve separate models of context costs more than context is worth. The regression shares its weights over all products.

**Adapting itself pays:** every quick rule cost 33 to 44% less than the first month's order kept throughout. **The governor** (one product per store) cost 19.74.

**Time:** ours took 1.7 ms per order, the rival 0.002, partly because the rival handles all products at once.

## Interpretation

- Demand moves all the time and every method is told about every order. A memory of about five days is then good for nearly every product. The manager pays for *learning* how fast to forget what a fixed setting already gets right.
- It changed the order on 54% of days, the rival on 38%. That suggests that it follows noise. We did not test this.
- The forecast from 123 screening stores, that there was nothing to win by adapting the memory, came true. It was one forecast in one domain.
- LinUCB with the discounts used in experiments 38 to 46 (0.99) would have lost to ours by 12.5%. Naming *that* as the rival would have produced a win.

## Limitations

- One retailer, assumed prices, quieter days, goods that last a day, and an order that is assumed not to affect demand.
- **The guess** of 1.3 was chosen where the truth was known. A real shop could not choose it so.
- **H3's placebo makes all memories equally good on average, which gives luck more room than the real record had.** That is why the "gain" is below luck. The test can miss a small true gain.
- **Detect and restart** ([Chen, Lyu, Yuan and Zhou](https://arxiv.org/abs/2509.18709)) is our rebuild of their algorithm 2, for hidden demand; no code was found. It starts from the largest order and rules out others slowly. With a largest order of four times the usual and under 600 days, that is ruinous. Their own tests
  reported only the version for known demand. This is no verdict on it.
- Not measured, though specified: the calibration of predicted profits, a price per change of rule, and recovery after single shifts. Not run: GLR-klUCB.
- "Held out" means other stores over the same dates.

## Consequences

1. The manager is not recommended for ordering, nor where every option's outcome is known or can be guessed each time. Its recommendation for repeated choices among routes, where only the chosen one is seen, is unaffected.
2. By the roadmap's stop rule, no more ordering experiments with it.
3. The 435 unopened stores stay closed.

## Reproduce

```
python experiments/exp48_fresh_food/data.py PARQUET dev.npz development
python experiments/exp48_fresh_food/data.py PARQUET held.npz "held out" --design c9d2cb7
PYTHONPATH=. python experiments/exp48_fresh_food/calibration.py dev.npz     # 10 minutes on four cores
PYTHONPATH=. python experiments/exp48_fresh_food/run.py held.npz            # 10 minutes
PYTHONPATH=. python experiments/exp48_fresh_food/headroom.py held.npz
```
`PARQUET` is the training file of FreshRetailNet-LT. Outputs, with every store's score: [`output/`](output).
