# Experiment 37: does it hold on real data?

**Short answer: not convincingly.** The two required hypotheses passed. But a
simpler method, discounted LinUCB with a second setting that was also chosen
in simulation, had a third less regret on the real network links than the
recommended method. In simulation the order was the opposite. And the
differences among the good methods are worth under 1% of latency.

## Hypothesis

Set before any method had met the data (commit `44adb7f`). "Not worse" means
that the upper 95% limit of the difference is under 10%.

| | hypothesis | result |
|---|---|---|
| H1 | links: not worse than `linucb` | **held**, 30% better [18, 43] |
| H2 | links: better than a moving average | **held**, 81% better [77, 86] |
| H3 | links, zones a to d: better than assuming no change | **not shown**: 46% better [-4, 101], p = .37 |
| H4 | links, zones e and f: gives up under 1% of latency | **held**: -0.01% [-0.72, +0.48] |
| H5 | clicks: not worse than assuming no change | **not shown**: 21% better [-26, 67] |

The rule set beforehand allowed the claim "the advantage holds on real data"
if H1 and H2 held. **The claim is not made.** H1 named the weaker of the two
LinUCB settings, the one tuned over the original and other domains together.
Against the other, a planned secondary comparison, the method loses.

## Background

Every earlier result came from simulations designed by the method's author.
`docs/real-data.md` describes how these datasets were chosen.

## Methodology

- **Links.** AWS, Virginia, 100 days. From each of six zones, which of five
  others answers fastest? A choice every 10 seconds, 43,200 per block of five
  days, 116 blocks. All links were measured together, so each choice is
  answered with what really happened. Learned from log round trips, scored
  in microseconds against each hour's median.
- **Clicks.** KuaiRand's randomly shown videos. Which of the ten commonest
  topics? Ten consecutive blocks of about 3,860 steps. Every step offers one
  real showing of each topic. Scored on each topic's click rate over the
  whole period, which assumes that rates do not change.
- There is no informative state in either.

## Baselines

`no_drift` is the same method told that nothing changes. `linucb`,
`linucb_away` and `window_linucb` are discounted and sliding-window LinUCB.
`moving_average` tries a random option in 3% of steps. `change_detecting`
adapts Besson et al. (JMLR 2022). `best_single` and `last_hours_best` see every
option's outcome, so they are references, not rivals.

## Variables

Method; dataset; zone; block. All settings came from simulation
(`output/calibration.txt` for the moving average; experiments 34 and 35 for the rest).

## Metrics

Mean regret after 100 random steps; share of retries.

## Results

Links, microseconds per call. The best link takes about 528.

| | a | b | c | d | e | f | all |
|---|---|---|---|---|---|---|---|
| `linucb_away` | 2.1 | 1.8 | 2.6 | 5.3 | 2.5 | 1.0 | **2.6** |
| `window_linucb` | 2.3 | 2.0 | 5.0 | 9.6 | 3.3 | 0.1 | 3.8 |
| **recommended** | 2.3 | 1.7 | 2.8 | 10.1 | 4.6 | 0.4 | **3.8** |
| `linucb` | 4.0 | 2.0 | 7.3 | 15.7 | 2.7 | 0.0 | 5.5 |
| `no_drift` | 6.4 | 1.0 | 8.5 | 15.9 | 4.4 | 0.0 | 6.4 |
| `moving_average` | 13.5 | 14.3 | 22.3 | 36.5 | 23.3 | 10.6 | 20.6 |
| `change_detecting` | 26 | 27 | 76 | 52 | 36 | 63 | 47 |
| random | 123 | 135 | 367 | 206 | 145 | 326 | 216 |
| *best single link* | 3.7 | 0.1 | 6.5 | 3.8 | 4.4 | 0.0 | 3.2 |
| *last hour's best* | 0.5 | 0.2 | 0.6 | 1.1 | 0.9 | 0.0 | 0.6 |

Clicks, lost per 100 showings. The best topic gets 25.1.

| recommended | `window_linucb` | `linucb_away` | `no_drift` | `change_detecting` | `moving_average` | `linucb` | random |
|---|---|---|---|---|---|---|---|
| **2.7** | 3.3 | 3.4 | 3.4 | 3.7 | 3.7 | 4.1 | 7.9 |

## Statistical analysis

Paired by block, averaged over zones because zones share links: 20 blocks for
links, 10 for clicks. Holm over all twelve comparisons.

- Links: better than `linucb` (p = .005), `moving_average` and
  `change_detecting` (both p = .0002); **49% worse than `linucb_away`**
  [30, 69], p = .0006; level with `window_linucb` (p = .98).
- Clicks: better than `linucb` (33%, p = .013). No other difference is
  significant, with only ten blocks.

## Interpretation

- **The method adapts on real data**, untuned: it gets within 1% of the best
  link's latency, while probing 1.4% of the time.
- **Its advantage over simple methods did not carry over.** Experiment 35 had
  it 29% *better* than `linucb_away` on generated domains. The two LinUCB
  settings differ by a factor of two here, so which rival is
  named decides the verdict. That is a warning about the simulated milestone.
- **Most of the loss is not probing.** In a later look at 12 blocks
  (`output/why.txt`), most regret came from using a link that was no longer
  best; retries were a smaller part. Zones d and e are the weak spots.
  Why it is slow there was not established.
- **The stakes are small.** The recommended method and `linucb` differ by
  0.3% of latency; by the rule set beforehand that is negligible, and so is the
  loss to `linucb_away` (0.24%). The 3.2% over the moving average is not,
  but much of it is the price of that rule's random tries.
- **Where every option can be measured, measure.** Last hour's best beats
  every learner. Learning from one's own choices matters only when trying
  an option is costly.
- **`change_detecting` is not a verdict on the published method.** This
  version assumes Gaussian noise. It raised 49 to 119 alarms per block, even
  between steady links, and each alarm adds forced tries. Long-tailed round
  trips are the likely cause.

## Limitations

- For clicks, the line `last_hours_best` in `output/run.txt` covers the last 360
  showings, not an hour. The script now labels it so; it is not used above.
- One cloud region, 2018 to 2019, and one app. Zones share links; consecutive
  blocks are not fully independent.
- The datasets' summaries were known when the hypotheses were written.
- The clicks are scored as if nothing changed, and only daily change was ruled
  out beforehand.
- No state, no lasting effects: planning, structure and context, on which the
  assembled agent relies, are untested on real data.
- The recommended method costs about 30 times more computation per step than LinUCB.

## Future experiments

1. Why does it hold on to a link too long? Study that in simulation, with
   long-tailed and slowly wandering noise like these, then test once on *other*
   regions of the same dataset. The Virginia data is now used up for tuning.
2. Name the *strongest* simple rival in the main hypothesis from now on.
3. Real data with an informative state and costly trials.
