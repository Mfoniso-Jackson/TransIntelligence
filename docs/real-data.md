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
| **RIPE Atlas, pings between anchors** | all measured together | yes | **yes, in 19 of 61 pairs** | years, every 4 minutes | **use: the test on other networks** |
| RIPE Atlas, pings to DNS root servers | all measured together | yes | rarely: in 9 of 11 places one or two equal servers lead | years, every 4 minutes | no |
| Zozo Open Bandit, random log | random, uniform | yes | cannot be told from clustered clicks | no | no |
| LLM provider latency (llmlatency.dev) | all measured together | yes | a little | 39 to 158 daily values per region | no; better with the raw probes |
| Yahoo Today Module (R6) | random | not checked | said to | 45.8 million rows | needs an application by the user |

CALM's Central Canada, Frankfurt, North California and Tokyo became the test of [experiment 42](../experiments/exp42_authors_code/RESULTS.md) and are used up.
Ireland, Mumbai, North Virginia and Oregon became the test of [experiment 43](../experiments/exp43_never_locked_out/RESULTS.md) and are used up too.
Candidates not examined: CALM's Paris, Seoul and Sydney, GeoCables (daily values), the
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

## RIPE Atlas, pings between anchors

Screened on 30 December 2026, for a repeat of experiment 43 away from AWS. RIPE Atlas is a public measurement network. Its anchors are small servers hosted by
independent organisations, and every anchor pings every other each 240 seconds. The choice is that of experiments 38 to 43: go direct, or through
a third place. 565 anchors, in 407 networks and 79 countries, have been connected since before 2024.

Twelve, drawn at random, were screened over April to June 2025 (`experiments/exp44_ripe_atlas/`): 61 pairs had enough data. Six routes per pair were picked on
the first ten days and judged on the other eighty.

| compared with the best single route in hindsight | mean over 61 pairs | range |
|---|---|---|
| early favourite, never changed | +0.35% | |
| last hour's best | -0.97% | -8.3% to +0.3% |
| each hour's best | -1.10% | -8.9% to +0.1% |

In 19 pairs the leading route leads under 90% of the hours, and in most of the others following the leader is worth nothing. So it tests both sides: noticing
change, and not paying for vigilance where there is none.

**What it can show.** Whether experiment 43's lead holds on independent networks, other dates and a slower rhythm.

**What it cannot.** It is latency again, not another kind of decision. No traffic is really forwarded: a route through a third place is the sum of two pings. Pairs
share anchors, so they are not independent; a test should use separate groups of anchors, and treat the group as the unit.

**Rules for use.** The twelve screened anchors are development data. Positions 12 to 171 were the test of [experiment 44](../experiments/exp44_ripe_atlas/RESULTS.md) and are used up; the other 393 have not been looked at. The drawn order is stored in `anchors.json`, because
drawing again gives another one. The [terms](https://atlas.ripe.net/assets/legal/RIPEAtlasServiceTermsandConditionsV3.4.pdf) (version 3.4, article 4.5) allow research;
**commercial use needs prior permission from the RIPE NCC**. The data are not copied here.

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

## Choosing an AI model for each question

**Status: used in [experiment 39](../experiments/exp39_routing_models/RESULTS.md); RouterBench is no longer unseen.** Here context matters
and options differ in price.

| dataset | size | verdict |
|---|---|---|
| **SPROUT** | 44,241 prompts, 13 models, every model scored on every prompt, token counts | **use to develop** |
| **RouterBench** | over 30,000 prompts, 11 models, scores and costs | **used once as the test**, after only its file structure and some prompt names had been looked at |
| **LLMRouterBench** ([data](https://huggingface.co/datasets/NPULH/LLMRouterBench), [paper](https://arxiv.org/abs/2601.07206), MIT) | 23,423 questions used, 12 large and 11 small models of 2025, scores and recorded costs | **used once as the test of [experiment 40](../experiments/exp40_tougher_rivals/RESULTS.md)** |
| **R2-Bench, EmbedLLM** (from [RoutingCompendium](https://huggingface.co/datasets/Wikit/RoutingCompendium-perf)) | about 60,000 questions, 10 and 108 models, scores; costs estimated from prices | **used once as the test of [experiment 41](../experiments/exp41_test_first/RESULTS.md)** |
| AutoBench router benchmark | 252 questions, 20 models | too few questions |

Worth is score minus a price per dollar. With prices from the authors' model
card, a router trained on 30,968 prompts and scored on 6,637 others:

| a dollar per 1000 calls costs | best single model | knows prompt length | knows its words | knows its source |
|---|---|---|---|---|
| 0.005 | 0.823 | 0.832 | 0.846 | 0.855 |
| 0.01 | 0.804 | 0.822 | 0.839 | 0.848 |
| 0.05 | 0.790 | 0.803 | 0.807 | 0.817 |

- **There is something to gain.** Knowing the words, a router matched the
  best single model's score (0.849 against 0.848) at $1.07 instead of $5.00 per 1000 calls.
- **That is a ceiling for learners, not a result of ours.** It saw every
  model's answer to every training prompt. A learner in use sees only the answer it paid for.
- **It needs context of many numbers.** The kernel's models took one until experiment 39. Prompt
  length alone gets 38% of the words' gain at 0.005, 51% at 0.01 and 77% at 0.05.
- **Nothing changes over time in it.** Price changes or a model getting worse would have to be simulated on top.
- Scores appear to come from an AI judge; the models are from 2024.
- Neither dataset's page states a licence, so neither is redistributed here.

The field is crowded: [ParetoBandit](https://arxiv.org/abs/2604.00136)
already combines budgets with forgetting; see also
[BaRP](https://arxiv.org/abs/2510.07429),
[PILOT](https://arxiv.org/abs/2508.21141) and
[NeuralUCB routing](https://arxiv.org/abs/2603.30035). These were seen in
search results only, not read.

## FreshRetailNet-LT, daily sales of fresh food

Screened on 30 December 2026 for [milestone 11](milestone11/research-proposal.md): how much of one product should one store order for a day? 1,057 stores, 576 products, June 2023 to July 2025.
Split by store before looking: 123 for screening, 299 for development, 635 held out and unread.

- The best quantity really changes: the best order of each 28 days beats the best fixed one by 26% in the median product, against 3% with the days shuffled.
- A moving quantile over seven days already follows that. Switching between memory lengths gains nothing beyond luck. Knowing price and weekday saves 8%.
- Taking sales for demand costs 147% more; a rule that uses only "sold out or not" costs 3% more than knowing demand.
- **48.6% of days have a sell-out**, where the card says about 20%. Demand is known only on the other days. Units are normalised and there are no costs.

Scripts and outputs: `experiments/real_data_screening/fresh_retail*`. No method of ours has been run on it.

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
- SPROUT: *CARROT: A Cost Aware Rate Optimal Router*, [arXiv:2502.03261](https://arxiv.org/abs/2502.03261); [data](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT). Prices were taken from a search excerpt of the authors' model card, matched by order; all 13 were later checked against Table 2 of the paper and agree.
- [RouterBench](https://huggingface.co/datasets/withmartian/routerbench), [AutoBench router benchmark](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10) (CC BY 4.0).
- [FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT), CC BY 4.0; its authors are not named yet. Related paper on the 50K version: [arXiv:2505.16319](https://arxiv.org/abs/2505.16319).
