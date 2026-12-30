# A shrinking advantage: following one adaptive agent from its author's simulator to real decision logs

**Draft 1, December 2026. Not submitted, not reviewed by anyone outside the project.**
Authors: *to be completed.*

> Note for the author, to remove before submission: the code, experiments and this text were
> produced with an AI coding assistant. Venues require this to be disclosed.
> Items marked **[TODO]** are open.

## Abstract

Methods for acting in a changing world are mostly evaluated in simulators
written by their authors. We follow one adaptive decision method through
twelve experiments in which its surroundings became less and less our own: from the
simulator it was developed in, to other simulated domains, to generated domains with
held-out kinds of change, to real network and click logs, to about 120,000
questions answered by commercial and open language models. Hypotheses, settings and decision
rules were committed before each evaluation. At home, the method had up to 81% less regret than a
standard rival, discounted LinUCB. The first time it left home it had 28 to 113% *more*.
Redesigned, it had 20% less over ten generated kinds of change. On real network links another
setting of the same rival, also chosen in simulation, beat it by a third; after one repair the two were level on fresh routes, and after a second our method had 62 to 70% less regret on others, a gain of about 0.2% of latency. Frozen, it then had 28 to 44% less on independent networks, against rivals tuned there. Two published methods for changing conditions,
one in its author's code, fell well behind in simulated domains and, before the second repair, were level on real routes once tuned in hindsight. On language-model routing it kept
a lead of about 0.6 points of 100 over learners built for change, and no significant lead over
a running average started from twenty sample questions. The mechanisms are known ones; we claim no new algorithm. What we offer is the record, and
three practical lessons: simulated advantages predicted neither the size nor the order of real ones, the choice of
which rival to name decided a verdict, and the simplest good baseline was the last we ran, and only after a reviewer objected.

## 1. Introduction

An agent whose options change must notice when what it knows has gone out of
date, and pay to find out. There are many methods for this, most with
guarantees, and most tested on synthetic data (Gerogiannis et al. [2025] make the same
observation). How much of a measured advantage is left when the test is no longer the
author's own is rarely reported for a single method.

We report it for ours. The project began as an attempt to build an agent
that governs its own models: detecting when they fail, testing challengers, and judging its own reliability.
Thirty-two experiments in our own simulator gave mixed but, in the end, encouraging results. Then we tested it elsewhere.

**Contributions.**

1. A case study: the same line of methods, evaluated at increasing distance from where it
   was developed, with rules fixed beforehand and every reversal reported (sections 4 to 6).
2. An ablation, in simulation, of an agent that combines tracking drift, inferring which hidden source matters,
   planning, and rechecking old answers, in worlds where actions have lasting effects (section 5).
3. A comparison of learners for choosing language models, in which testing calls
   are paid for and simple habits, such as "test once, then commit", are rivals (section 6).

**What we do not claim.** No new algorithm, no theory, no general intelligence. Section 2
lists what each part is a version of.

## 2. Related work

**Tracking change at an unknown rate.** Our method keeps, for each action, a bank of
Kalman filters that differ in assumed drift, and serves the one that has predicted best. Banks of filters
are due to Magill [1965]; dynamic model averaging [Raftery et al. 2010] averages over
models under forgetting. For bandits, Xu et al. [2013] combine Thompson sampling with dynamic models and study decay rates;
Urteaga and Wiggins [2018] use sequential Monte Carlo for changing rewards and average over unknown dynamics; Gornet and Sinopoli [2024] treat linear Gaussian rewards with
unknown dynamics; Werge et al. [2023] give weighted Bayesian inference for linear contextual bandits. Not having to know the rate has been treated
with guarantees by Cheung et al. [2019] (bandit over bandit) and Wei and Luo [2021] (a black-box reduction), and in practice
by Gerogiannis et al. [2025] (any stationary bandit plus a change detector).

**What to recheck.** We value a retry by the expected improvement of the
decisions it will inform, over a limited horizon. That is a knowledge-gradient rule [Ryzhov et al. 2012], itself an instance
of the value of information [Howard 1966]. That information which soon loses its use should be sought less is the central idea of
predictive sampling [Liu et al. 2023], which has a regret bound; ours has none. Their experiments take the dynamics as known; ours estimates them.

**Agents in changing worlds.** Keeping several models and switching between them goes back to Doya et al. [2002] and da Silva et
al. [2006]; Alegre et al. [2021] add detection with bounded false alarms, Nagabandi et al. [2018] recall of old models.
Feng et al. [2022] and Zhang et al. [2023] combine causal structure with adaptation, which is the nearest to our combined agent. **We
have not run any of these.**

**Choosing language models.** CARROT [Somerstep et al. 2025], RouterBench [Hu et al. 2024] and LLMRouterBench [Li et al. 2026] provide data. ParetoBandit
[Taberner-Miller 2026] forgets geometrically and paces a budget; OrcaRouter [Bao et al. 2026] starts a bandit from offline
tests of every model, as our learners in section 6 do. Li et al. report that several recent
routers fail to reliably beat a simple baseline. Our finding agrees, for learners that adapt.

**Strong simple baselines.** Bietti et al. [2021] found a greedy method
close behind the best contextual bandit on over 500 datasets, all stationary; they name that as a key limitation.

## 3. Method and rules of evaluation

**Drift.** For each action and each of nine drift rates, a filter over the effect
of the state, or of several context numbers. Rates are scored by one-step predictive likelihood. An unchecked answer
is assumed to go stale at no less than a minimum rate; this widens its uncertainty and leaves the answer alone.

**Probing.** An action other than the current best is retried if its expected value of information, over a
short batch of trials and the last few states seen, exceeds what the retry gives up.

**In the full agent** (section 5): inference of which of several watched sources drives the
state, and dynamic programming over the learned effects.

**Rules.** For each experiment, hypotheses, seeds, settings and the decision they lead to were committed to version
control before evaluation. In the committed comparisons, seeds or data used for tuning were not used for testing, and each real data set was used as a
test once. Checks made afterwards do not have that separation: a rival given its best setting on the test data (Tables 2 and 3, section 6), and the
repaired rule of experiment 41, which met data already used. They are marked where they appear. Differences are paired by seed, block or stream, with bootstrap 95% intervals and permutation tests, corrected by Holm's
method within an experiment. "Not worse" means that the interval excludes a loss of 10%, or 0.5 points in section 6.
Commits, failures and corrections are in the repository.

**The method changed along the way**, in answer to failures. Table 1 therefore follows a line of methods, not one frozen system. Within an experiment nothing
was changed after evaluation began, except for reruns after bugs, which are recorded.

## 4. Leaving home

**Table 1. The advantage at growing distance.** Regret relative to the rival; negative is better for ours.

| where | rival | difference |
|---|---|---|
| home, linear and nonlinear (exp. 33) | discounted LinUCB | -42%, -81% |
| three other simulated domains (33) | the same | **+28%, +58%, +113%** |
| generated domains, first redesign (34) | the same, retuned | -10% [-17, -1], not significant |
| generated domains, ten kinds, four of them new (35) | the same | -20% [-22, -18] |
| real network links in one region (37) | LinUCB as named in H1 | -30% [-43, -18] |
| real network links in one region (37) | LinUCB, second setting | **+49%** [30, 69] |
| real routes between regions, revised (38) | LinUCB, two strongest | -38% [-85, 4], -34% [-88, 9], not significant |
| routes between four other regions (42) | the same two | -14% [-57, 40], **+2%** [-37, 59], not significant |
| routes between four more regions, second repair (43) | the same two | -68% [-104, -34], -62% [-112, -21] |
| routes between independent networks, nothing retuned (44) | the same two | -32% [-48, -17], -34% [-53, -17] |

![Figure 1: regret of our method relative to each rival, with 95% intervals](figure1.svg)

*Figure 1. Table 1 as a picture, one row per rival.*

*The nonlinear home comparison favours our method, which is told the form of the response. The first three rows of the table test
a change-detecting predecessor, the others the drift tracker.*

**The first failure** had a plausible cause: the predecessor looked for sudden changes, and the new domains drift all the
time. Told that nothing drifts, the redesigned method had almost three times the regret (exp. 34), which supports this.

**The second** is more awkward. Two settings of LinUCB, both chosen in simulation, differed by a factor of two on real links. Our hypothesis named the
weaker one and passed. The other was a planned secondary comparison and reversed the verdict. We did not make the claim that our rule allowed.
In simulation our method had beaten that same setting by 29%.

**Stakes.** The good methods on network links differ by under 1% of latency. Where every option can be measured at once, using last hour's
best beat all learners. On randomised video clicks, the other real data of experiment 37, our method had the lowest
average loss but was significantly better than only one of six rivals.

**Rivals we did not write** (exp. 42). GLR-klUCB [Besson et al. 2022] was run in its author's package, DAL [Gerogiannis et al. 2025] in our rebuild,
since we found no code. Both were tuned on our development data for each arena.

**Table 2. Regret of our method relative to published rivals** [95% CI].

| arena | rival | settings chosen beforehand | rival's best setting on the test data |
|---|---|---|---|
| simulated domains, nine kinds of change | GLR-klUCB | -46% [-52, -41] | -45% [-51, -39] |
| | DAL (rebuilt) | -40% [-46, -34] | -40% [-46, -34] |
| | discounted LinUCB | -31% [-39, -24] | -17% [-23, -10] |
| real routes | GLR-klUCB | -75% [-119, -38] | -13% [-43, 31] |
| | DAL (rebuilt) | -36% [-55, -20] | -4% [-29, 26] |
| | discounted LinUCB | +2% [-37, 59] | +16% [-30, 81] |

The left column alone would have been a success on both arenas. The right one shows that on real routes it was mostly tuning, and that no good
method can be told from another there. In simulated domains the lead stands. We designed those.

**A failure found on the way.** The largest single loss on the new routes came from one five-day block. The best route was slow for a few minutes near the start; our method
left it and never tried it again, though the rule of section 3 exists to prevent just that. A retry was valued by its next 60 choices, when a better route would have paid for days.

**The repair** (exp. 43) tries an option again soon after a bad surprise, then at doubling intervals, and retries every option within a small budget.
It was developed in simulation and frozen before four more regions were read. There it halved our method's regret (-47% [-64, -31]) and cost
nothing detectable in simulated domains (+2% [-1, 5]). The lead over LinUCB remained when that was tuned on the test data (-49% [-79, -22]), and over DAL likewise
(-40% [-53, -27]). This was the third set of routes, after two without a significant lead. GLR-klUCB was not run there. The gain is about 0.3 ms on 134 ms.

**The repeat** (exp. 44) left AWS. RIPE Atlas anchors are small servers hosted by independent organisations. We used 65 pairs in 18 separate groups, for fifty days, with the group as the
unit. Our method was frozen; three rivals were tuned on other anchors, and in development had looked better than ours. We expected not to beat them. Ours had 28% [11, 47] less regret than the
tuned LinUCB, 36% [14, 63] less than a tuned sliding window and 44% [19, 83] less than DAL. With settings chosen on the test itself, rivals were still 26 to 28% behind, for DAL not significantly
(p = .06). The lead comes from the 35 pairs in which the best route changes. In the other 30, a LinUCB with long memory was better in all but one. That the repair is what helped was not shown (-55% [-164, +12]).

## 5. The combined agent, in simulation

Two worlds in which actions have prices and lasting effects: keeping stock and maintaining a machine. One of three watched sources also
pushes the state, and hands over midway. The effects of actions change by drift, jumps or outages.

**Table 3. Regret, percent of what random play loses** (40 seeds; mean of six cells).

| | regret | cost of removing it [95% CI] |
|---|---|---|
| **full agent** | **5.6** | |
| no planning | 64.8 | 59.2 [56.1, 62.6] |
| no rechecking | 22.0 | 16.4 [11.2, 22.6] |
| no drift tracking | 16.9 | 11.3 [9.7, 12.9] |
| no source inference | 9.1 | 3.5 [2.7, 4.3] |
| regression on all readings, same planning | 8.9 | |
| the same, best setting chosen on the test seeds | 7.6 | |

Where a part should be useless, having it cost under a point. **We built these
worlds so that each part could matter.** The table shows that the parts work and combine, not that
real problems need them. In stock-keeping with drift or jumps the plain regression did as well.

## 6. Choosing language models

A question arrives, a model is chosen, and only that model's score and cost are seen. Worth is score minus price times cost, in points
of 100. All learners read the same six numbers per question, derived from its words on separate data. Two kinds of change are simulated on
real answers: the best model declines for a while, or becomes five times dearer.

**Table 4. Our method's lead, in points** [95% CI].

| test data | rival | lead |
|---|---|---|
| RouterBench, 36,497 questions (39) | LinUCB, nothing changes | +0.32 [-0.65, +1.55] |
| | LinUCB, simulated change | +2.44 [+1.80, +3.18] |
| LLMRouterBench, 23,423 (40), all kinds | ParetoBandit's learner | +0.59 [+0.32, +0.87] |
| | LinUCB that learns its forgetting | +0.62 [+0.19, +1.08] |
| R2-Bench and EmbedLLM, 60,471 (41) | test once, then commit; real answers only | **+0.49 [-0.24, +1.30]** |
| | the same, with simulated change | +2.77 [+1.82, +3.68] |
| | running average from 20 samples; real answers only (follow-up) | **+0.28 [-0.23, +0.90]** |
| | the same, with and without simulated change (follow-up) | **+0.50 [+0.06, +1.07]**, p = .20 corrected |
| | LinUCB that learns its forgetting, all kinds | +0.41 [+0.13, +0.71] |

- The lead over other learners is real and small. In experiment 40 it was largest where nothing
  changed, so tracking change is probably not its cause.
- With settings chosen in hindsight, a LinUCB that forgets faster was level in experiment 39, and one that learns its forgetting was level in
  experiment 40. In experiment 41, the lead over the latter was no longer significant when both started from the same sample.
- **The simplest good rival came last.** Our first "test again now and then" rule was 0.9 points behind. An automated code review
  noticed that it ignored answers it had paid for. The repaired rule, tuned on development data, keeps the model with the best running
  average, forgets 0.5% a step, never tests again and never reads the question. It is not significantly behind our method. The test data had
  been used once by then, so this corrects a rival and is not a fresh test.
- In experiments 40 and 41 every learner stayed below the best single model in hindsight, over 2000 and 3000
  questions. In experiment 39, two learners passed it on average over all 36,497 questions.
- ParetoBandit's learner was rebuilt from the paper, without its budget pacer and offline start. The author's own code for the learner scored the same on
  these streams (56.23 and 56.21). This is not a comparison with the whole system.

## 7. What we learned about evaluating

1. **Leave home early.** Thirty-two experiments in our own simulator had internal controls, corrections and
   replications, and no outside rival that explores. The first such rival reversed the result.
2. **Name the strongest simple rival, and more than one setting of it.** One of our hypotheses passed because it named the weaker.
3. **Put the simplest practice in first.** "Test everything once and commit" came in experiment 41, and a properly built running average after it. Together they ended the search for a product.
4. **Give rivals hindsight.** Letting a rival choose its settings on the test data is unfair to one's own method. It shows how much of a lead is tuning: on real routes, nearly all of it (Table 2).
5. **A committed decision rule can be too generous.** In experiment 37 we did not make a claim that our rule allowed.
6. **Have rivals reviewed as carefully as your own method.** We build a weak rival without noticing, because its failure looks like success.

7. **Repeat the encouraging result.** A lead of a third over LinUCB on real routes, not significant, was gone on the next four regions. The repeat also showed the defect whose repair gave a significant one.

## 8. Limitations

- One project, one line of methods, one team that also built most of the simulators. The lessons are observations, not laws.
- The simulated domains favour what we thought of. On real data, change was observed only in the network links; for language models it was simulated, and
  call costs in experiment 41 were estimated.
- Choices between experiments were adaptive. Corrections cover each experiment, not the whole sequence.
- Not run: the published agents of section 2, bandit over bandit, the black-box reductions, predictive sampling. DAL was run only in our rebuild, whose exploration
  had to be scaled up to act at all at our horizons. In experiment 37, Besson et al.'s method was our adaptation; in experiment 42 it was the author's code.
- The routes of experiments 38, 42 and 43 come from one provider and the same dates. Experiment 44 repeats the last lead on other networks, but it is latency again.
- Short records: 18 to 20 blocks or groups of network data, 10 blocks of clicks, 10 to 17 streams of questions.
- No regret bound for our method.

## 9. Conclusion

An adaptive method that looked strong where it was made was beaten elsewhere and repaired twice. It ended with a clear lead on network routes, repeated on independent networks and worth fractions of a millisecond, and on language models with a small lead over good learners and no
demonstrated one over a running average. Whether adaptation is worth its trouble depends on how often real options
change, and our data cannot say. Records of that would be worth more than another method.

## Reproducibility

Code, commits, seeds and outputs: the project repository, experiments 33 to 44. No third-party data or code is redistributed; sources are in
`docs/real-data.md`. The code is under the MIT licence. **[TODO]** Archive a release.

## Before submission [TODO]

- The title fits the story less well since experiment 43. The repeat (experiment 44) held. A candidate: "Lost and partly regained: following one adaptive agent from its author's simulator to real decision logs".
- Predictive sampling, and a bandit over bandit, are the nearest relatives not yet run. Ask the DAL authors for their code.
- Authors, disclosure of AI assistance, and a reader outside the project.
- Read the starred papers in full, and check the † entries.

## References

Checked against the arXiv or publisher record, December 2026, except those marked †, which rest on the project's earlier notes or on search results and still need checking at the source. Papers marked * were read in abstract, or in passages only.

- *Alegre, Bazzan, da Silva. Minimum-Delay Adaptation in Non-Stationary Reinforcement Learning via Online High-Confidence Change-Point Detection. AAMAS 2021. [arXiv:2105.09452](https://arxiv.org/abs/2105.09452)
- *Bao, Tian, Zhang, Chen et al. OrcaRouter. 2026. [arXiv:2605.30736](https://arxiv.org/abs/2605.30736)
- *Besson, Kaufmann, Maillard, Seznec. Efficient Change-Point Detection for Tackling Piecewise-Stationary Bandits. JMLR 2022. [arXiv:1902.01575](https://arxiv.org/abs/1902.01575)
- *Bietti, Agarwal, Langford. A Contextual Bandit Bake-off. JMLR 2021. [arXiv:1802.04064](https://arxiv.org/abs/1802.04064)
- *Cheung, Simchi-Levi, Zhu. Learning to Optimize under Non-Stationarity. AISTATS 2019. [arXiv:1810.03024](https://arxiv.org/abs/1810.03024)
- †da Silva, Basso, Bazzan, Engel. Dealing with Non-Stationary Environments Using Context Detection. ICML 2006.
- †Doya, Samejima, Katagiri, Kawato. Multiple Model-Based Reinforcement Learning. Neural Computation 14, 2002.
- *Feng, Huang, Zhang, Magliacane. Factored Adaptation for Non-Stationary Reinforcement Learning. NeurIPS 2022. [arXiv:2203.16582](https://arxiv.org/abs/2203.16582)
- *Gerogiannis, Huang, Bose, Veeravalli. DAL: A Practical Prior-Free Black-Box Framework for Piecewise Stationary Bandits. 2025. [arXiv:2501.19401](https://arxiv.org/abs/2501.19401)
- *Gornet, Sinopoli. Restless Bandit Problem with Rewards Generated by a Linear Gaussian Dynamical System. 2024. [arXiv:2405.09584](https://arxiv.org/abs/2405.09584)
- †Howard. Information Value Theory. IEEE Trans. Systems Science and Cybernetics 2(1), 1966.
- *Hu, Bieker, Li, Jiang et al. RouterBench. 2024. [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)
- *Li, Zhang, Guo, Wang et al. LLMRouterBench. 2026. [arXiv:2601.07206](https://arxiv.org/abs/2601.07206)
- *Liu, Van Roy, Xu. Nonstationary Bandit Learning via Predictive Sampling. AISTATS 2023. [arXiv:2205.01970](https://arxiv.org/abs/2205.01970)
- †Magill. Optimal Adaptive Estimation of Sampled Stochastic Processes. IEEE Trans. Automatic Control 10, 1965.
- *Nagabandi, Finn, Levine. Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL. 2018. [arXiv:1812.07671](https://arxiv.org/abs/1812.07671)
- †Raftery, Kárný, Ettler. Online Prediction Under Model Uncertainty via Dynamic Model Averaging. Technometrics 52(1), 2010.
- *Russac, Vernade, Cappé. Weighted Linear Bandits for Non-Stationary Environments. NeurIPS 2019. [arXiv:1909.09146](https://arxiv.org/abs/1909.09146) (discounted LinUCB)
- †Ryzhov, Powell, Frazier. The Knowledge Gradient Algorithm for a General Class of Online Learning Problems. Operations Research 60(1), 2012.
- *Somerstep, Polo, de Oliveira, Mangal et al. CARROT: A Cost Aware Rate Optimal Router (SPROUT data). 2025. [arXiv:2502.03261](https://arxiv.org/abs/2502.03261)
- Taberner-Miller. ParetoBandit. 2026. [arXiv:2604.00136](https://arxiv.org/abs/2604.00136) (method and set-up read)
- *Urteaga, Wiggins. Sequential Monte Carlo Bandits. 2018. [arXiv:1808.02933](https://arxiv.org/abs/1808.02933)
- *Wei, Luo. Non-stationary Reinforcement Learning without Prior Knowledge: An Optimal Black-box Approach. 2021. [arXiv:2102.05406](https://arxiv.org/abs/2102.05406)
- *Werge, Wu, Akgül, Kandemir. Weighted Sequential Bayesian Inference for Non-Stationary Linear Contextual Bandits. 2023. [arXiv:2307.03587](https://arxiv.org/abs/2307.03587)
- *Xu, Yu, Turner, Regan. Thompson Sampling in Dynamic Systems for Contextual Bandit Problems. 2013. [arXiv:1310.5008](https://arxiv.org/abs/1310.5008)
- *Zhang, Li, Yang, Lu. Tackling Non-Stationarity in Reinforcement Learning via Causal-Origin Representation. 2023. [arXiv:2306.02747](https://arxiv.org/abs/2306.02747)

Data: KuaiRand ([arXiv:2208.08696](https://arxiv.org/abs/2208.08696)); R2-Bench ([arXiv:2602.02823](https://arxiv.org/abs/2602.02823)); EmbedLLM ([arXiv:2410.02223](https://arxiv.org/abs/2410.02223)); RoutingCompendium ([data](https://huggingface.co/datasets/Wikit/RoutingCompendium-perf)); CALM (see `docs/real-data.md`).
