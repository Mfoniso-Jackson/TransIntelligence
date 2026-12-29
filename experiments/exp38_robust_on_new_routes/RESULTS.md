# Experiment 38: a fix, tested on real routes it had not seen

**Short answer: the fix works, and the reversal of experiment 37 is not
repeated. A clear win over the best simple rival is not shown.** On routes
between four AWS regions the revised manager is not worse than any of three
LinUCB versions, by the margin set beforehand, and better than one of them.
It is worse than before in some simulated domains, so it does not become the default.

> **Added after experiment 42.** On routes between four other regions this was not repeated: discounted LinUCB was level with `robust`.
> The text below is unchanged. See [experiment 42](../exp42_authors_code/RESULTS.md).

## Hypothesis

Set before any method had met these routes (commit `d03959d`). "Not worse":
the upper 95% limit of the difference is under 10% of the rival's regret.

| | hypothesis | result |
|---|---|---|
| H1, decides | routes: not worse than each of three LinUCB versions | **held, narrowly**: upper limits +4%, +9%, -29% |
| H2 | routes: better than the manager as it was | **not shown**: 28% better [7, 53], but p = .08 after correction |
| H3 | generated domains: not worse than the manager as it was | **not shown**: 7% worse [2, 12] |
| H4 | Singapore's zones: gives up under 1% of latency | **held**: it gains 0.06% |

By the rule set beforehand, the revised settings are **recommended for
one-step choices like these, and are not the default**.

## Background

In experiment 37 a simple rival had a third less regret than the recommended
manager on real links, mostly because the manager stayed with links that
were no longer best.

## Methodology

- **Two causes, from simulation.** With long-tailed noise, a few very slow
  replies inflate the manager's idea of ordinary noise, and real changes look
  small. And a retry was valued only for its next 20 choices, while here
  a better route stays better for thousands.
- **Two changes.** `DriftConfig.outlier_limit` caps what one outcome can
  teach, at 3 predicted standard deviations. `ShortLivedAnswers(60)`, not 20.
- **Test data.** Four regions (London, Ohio, Singapore, Sao Paulo), six pairs. Go direct,
  or by way of a third region? A relayed round trip is the sum of its two
  legs, measured in the same ten seconds. The first ten days gave a shortlist of six routes per
  pair; the test is on the next 90 days, in 18 blocks of 43,200 choices.
  Also three zones of Singapore, with two links each.

## Baselines

`doubting`, the manager as it was. `linucb_away`, which came out best again
when LinUCB was re-tuned on the same data by the same rule. `linucb_long`,
the best LinUCB on experiment 37's links. `window_linucb`, `moving_average`, random.
`best_single` and `last_hours_best` see everything.

## Variables

Method; pair or zone; block. In the generated domains, kind and seed (1400 to 1439).

## Metrics

Regret in percent of the best route's latency; share of retries.

## Results

| | London-Ohio | London-Singapore | London-Sao Paulo | Ohio-Singapore | Ohio-Sao Paulo | Singapore-Sao Paulo | mean | zones |
|---|---|---|---|---|---|---|---|---|
| long sight only | 0.29 | 0.41 | 0.23 | 0.08 | 0.16 | 0.06 | **0.21** | 0.06 |
| **revised** | 0.20 | 0.36 | 0.52 | 0.06 | 0.16 | 0.05 | **0.22** | 0.04 |
| capped only | 0.21 | 0.41 | 0.53 | 0.06 | 0.28 | 0.08 | 0.26 | 0.06 |
| as it was | 0.39 | 0.46 | 0.51 | 0.11 | 0.29 | 0.11 | 0.31 | 0.09 |
| `linucb_long` | 0.20 | 0.82 | 0.12 | 0.09 | 0.78 | 0.04 | 0.34 | 0.03 |
| `linucb_away` | 0.19 | 0.79 | 0.18 | 0.06 | 0.88 | 0.05 | 0.36 | 0.07 |
| `window_linucb` | 0.75 | 0.85 | 0.38 | 0.16 | 0.74 | 0.12 | 0.50 | 0.06 |
| `moving_average` | 0.72 | 0.92 | 0.62 | 0.28 | 1.40 | 0.24 | 0.70 | 1.44 |
| random | 13.6 | 17.4 | 12.0 | 5.9 | 38.4 | 4.9 | 15.3 | 30.4 |
| *never learn* (after the fact) | 0.13 | 1.95 | 0.14 | 0.04 | 2.28 | 0.10 | 0.78 | 5.71 |
| *best single route* | 0.13 | 0.52 | 0.14 | 0.04 | 0.55 | 0.10 | 0.25 | 0.00 |
| *last hour's best* | 0.07 | 0.25 | 0.07 | 0.06 | 0.08 | 0.03 | 0.09 | 0.00 |

Generated domains, share of random play's regret: revised 9.4%, as it was
8.7%, `linucb_away` 11.8%, `linucb_long` 15.8%.

## Statistical analysis

Paired by block, averaged over pairs because they share links; 18 blocks.
Holm over all thirteen comparisons.

- Routes, revised: 38% less regret than `linucb_away` [-4, 85] and 34% less than
  `linucb_long` [-9, 88], neither significant. Significantly less than
  `window_linucb` (p = .005) and `moving_average` (p = .0003).
- Zones: better than the manager as it was (p = .001) and `linucb_away`
  (p = .003); against `linucb_long` inconclusive.
- Domains: 20% better than `linucb_away` (p = .0003). Where nothing changes,
  10% worse than the manager as it was (p = .01).

## Interpretation

- **The lead over LinUCB comes from two of six pairs**, London-Singapore and
  Ohio-Sao Paulo, where routes really change. On London-Sao Paulo LinUCB is
  about three times better. With 18 blocks that is not a dependable win.
- **Learning pays where things change, and only there.** Keeping the route
  that was best in the first ten days costs 0.78% on average, nearly all of it
  on those same two pairs. On the other four it is as good as learning, or better, except
  on Singapore-Sao Paulo. In one Singapore zone, though, the better link
  changed after the first ten days, and never learning costs 17%.
- **The stakes are still small.** Against never learning, the revised manager
  saves 0.55% of latency on average; 1.6% (2.7 ms) on London-Singapore.
- **The longer view did most of the work on routes**; adding the cap there was not
  clearly useful (8% worse, inconclusive). The cap helped in the zones and in
  simulation.
- **A likely side effect of the cap:** in the `mixed` domains, whose outcomes
  are right or wrong, regret rose from 11.8% to 17.4%. Rare successes probably look like
  outliers. Do not use it for such outcomes.

## Limitations

- Routes are composed, not measured: forwarding costs nothing here.
- One provider, one period. Pairs share links; blocks follow one another.
- The first ten days were used for the shortlist and seen before the design.
- H1's margin was met by less than one point against `linucb_long`.
- `never learn` was added after the results. The scoring rule in
  calibration was corrected once, before settings were chosen (see its docstring).
- Every route is measured in the data, so in this setting one could simply
  measure; the experiment is about what to do where one cannot.

- The cap leaves an outlier's say in the choice of rate to `worst_surprise` (25).
  A review of pull request 11 suggested limiting it as tightly. On simulated long-tailed
  links that looked better on 8 seeds, but not on 32 new ones (regret 77
  against 62 with frequent shifts, p = .09; 18 against 19 with rare ones), so it was left. Calibration
  used only 4 seeds per simulated cell and is as noisy.

## Future experiments

1. Learn how long an answer stays useful, instead of setting it (20 or 60).
2. A cap that suits right-or-wrong outcomes.
3. Real choices with an informative state, where simple LinUCB versions
   without the right form should be at a disadvantage, and with costly trials.
