# Real data: what was screened, and what is worth using

**Status: both datasets used once, in [experiment 37](../experiments/exp37_real_data/RESULTS.md); CALM's links
between regions, and Singapore's zones, in [experiment 38](../experiments/exp38_robust_on_new_routes/RESULTS.md).** December 2026.

The kernel's claim is that it handles *change*. A dataset can test that only
if

1. each option's outcome is known: either the choice was random, or every
   option was measured at the same time;
2. the options differ;
3. **which option is best changes over time**;
4. there is enough data to see a difference between methods.

Most public data fails the third or fourth.

| dataset | 1 | 2 | 3 | 4 | verdict |
|---|---|---|---|---|---|
| **AWS zone links, Virginia** (CALM) | all measured together | yes | **yes, in 3 to 4 of 6 zones** | 793,329 steps | **use: the test of change** |
| **KuaiRand-Pure**, random log | random | yes, 12 to 25% clicks | not by day | 1,186,059 rows | **use: a real control** |
| AWS zone links, Frankfurt (CALM) | all measured together | yes | no: one link always best | yes | no |
| Zozo Open Bandit, random log | random, uniform | yes | cannot be told from clustered clicks | no | no |
| LLM provider latency (llmlatency.dev) | all measured together | yes | a little | 39 to 158 daily values per region | no; better with the raw probes |
| Yahoo Today Module (R6) | random | not checked | said to | 45.8 million rows | needs an application by the user |

Candidates not examined: CALM's eleven other regions, GeoCables (daily values), the
Vienna drive tests.

## AWS links, Virginia

One request every 0.1 seconds between each pair of six zones, for 100 days
(November 2018 to March 2019). Seen from one zone, the choice is which of the
other five to call. Reduced here to the first round trip in each 10 seconds,
in microseconds:

| from zone | hours in which each leading link is best | random | best single link | last hour's best | best each hour |
|---|---|---|---|---|---|
| a | 84% / 16% | 653 | 536 | 528 | 526 |
| b | 93% / 7% | 623 | 483 | 484 | 482 |
| c | 90% / 10% | 882 | 517 | 510 | 509 |
| d | 84% / 16% | 835 | 644 | 640 | 636 |
| e | 99% / 1% | 786 | 644 | 641 | 640 |
| f | 100% | 814 | 483 | 483 | 483 |

**What it can show.** Whether a method finds the best link, follows real
changes, and does not pay for vigilance where nothing changes (e, f).

**What it cannot.** That adapting is worth much here. Following every change
saves at most 10 of 536 microseconds. The zones share links, so they are not six
independent tests. It is one cloud region, some years ago. There is no
informative state, unless recent readings or the hour are used as one.

Quality: about 900 zero readings in 13 million, to be dropped; the link
between a and f lacks about nine days.

## KuaiRand-Pure

Videos shown at random in an app's feed over 17 days, with clicks and
viewing. With the ten commonest tags as options, clicks range from 12 to
25%. The tags' *relative* appeal does not change by day (chi-square 135 on
144 degrees of freedom; 129 for long views). It may change with the time of
day (94 on 45), but clustering by user was not ruled out. So this is a real
place where adapting should not pay. Exposure is not uniform over videos,
so replay needs the observed shares.

## Why not Zozo

Its item-by-day variation looks like change: chi-square is about twice its
degrees of freedom. **But so is a placebo**, in which hours are put into
arbitrary groups (1.7 to 2.3). Clustered clicks explain most of it. And replay
would keep 60 to 90 clicks, so only differences of 42 to 51% could be seen.

## What was planned next, and then done

Experiment 37 (the plan's next number; its other experiments move up): the
frozen method of experiment 35 on both datasets, against discounted and
sliding-window LinUCB, a published method for changing bandits, "the best so
far", and "the last one that was best". The summaries above used all the
data, so nothing may be tuned on it. Hypotheses and the smallest difference
worth caring about come first.

## Sources and licences

The data is not in this repository. Checks: `experiments/real_data_screening/`.

- CALM: *Characterizing the Availability and Latency in AWS Network From the
  Perspective of Tenants*, IEEE/ACM Transactions on Networking,
  [doi:10.1109/TNET.2022.3148701](https://doi.org/10.1109/TNET.2022.3148701);
  [data](https://huggingface.co/datasets/iqbalha/CALM_Availability_and_Latency_Data), MIT.
- KuaiRand: Gao et al., CIKM 2022, [arXiv:2208.08696](https://arxiv.org/abs/2208.08696);
  [data](https://zenodo.org/records/10439422). CC BY 4.0 according to Zenodo,
  CC BY-SA 4.0 according to its authors' page; treat it as the stricter.
- Open Bandit Dataset: Saito et al., [arXiv:2008.07146](https://arxiv.org/abs/2008.07146), CC BY 4.0.
- [LLM latency tracker](https://huggingface.co/datasets/llmlatency/llm-latency-tracker), CC BY 4.0.
- Yahoo R6: [program description](https://library.mcmaster.ca/data/yahoo-webscope-program-datasets);
  non-commercial, for academics. Its site could not be reached from here.
