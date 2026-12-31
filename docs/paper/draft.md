# Lost and partly regained: following one adaptive agent from its author's simulator to real decision logs

**Draft 4, 31 December 2026. Not submitted, not reviewed by anyone outside the project.** Items marked **[TODO]** are open.
Authors: *to be completed.*[^ai]

[^ai]: **Use of AI [TODO: authors to correct until it is true].** An AI coding assistant wrote the code, ran the experiments, and drafted most of this text and many of the hypotheses, at the direction of the authors, who approved each stage. The authors take responsibility for the content.

## Abstract

Methods for acting in a changing world are mostly evaluated in simulators written by their authors. We follow one line of adaptive decision
methods through fifteen experiments outside the simulator it was built in: other simulated domains, real network and click
logs, about 120,000 questions answered by language models, and the sales of 179 shops. From the first experiment outside our simulator on, hypotheses, settings and decision rules were committed before evaluation, except in one that corrects a rival.

Regret is what a method loses by not always choosing the best option. In the first simulator our method had up to 81% less of it than a standard rival, discounted LinUCB, which gradually forgets old results. In the first three domains outside it, it had 28 to 113% *more*.
Redesigned, it had 20% less over ten generated kinds of change, but on real network links another setting of the same rival beat it by a third.
After two repairs it had 62 to 70% less regret on fresh routes and, frozen, 32 to 42% less on independent networks: a fraction of a millisecond. In choosing language models it led learners built for change
by about 0.6 points of 100, and a running average by no significant margin. In ordering fresh food, where every option could be judged daily, though after a sell-out only by a guess about the missed demand, a fading average beat it by 6%.

The mechanisms are known and we claim no new algorithm. Advantages in simulation predicted neither the size nor the order of
those on real data. In one experiment the verdict depended on which setting of the rival we had named beforehand. Two rivals that we had built ourselves turned out to be weaker than they should have been.

## 1. Introduction

A *bandit* problem is one of repeated choice: at each step a learner picks one of several options and sees the result of that option only.
It must balance trying options it is unsure of (exploring) against using the one that looks best (exploiting). In a *contextual* bandit it also sees some information before
each choice. We study the case where the options change over time, called *non-stationary*.

An agent whose options change has to notice when what it knows is out of
date, and checking costs something. There are many methods for this, most with
guarantees, and most tested on synthetic data (Gerogiannis et al. [2026a] make the same
observation). This paper measures how much of one method's advantage was left outside the simulator it was
built in, first in other simulated domains and then on real data.

The project began as an attempt to build an agent
that governs its own models: detecting when they fail, testing challengers, and judging its own reliability.
Thirty-two experiments in our own simulator gave mixed results that ended encouragingly. Experiments 33 to 48, reported here, tested it elsewhere.

**Contributions.**

1. A case study: the same line of methods, evaluated outside the simulator where it
   was developed, with rules fixed beforehand and losses reported (sections 4 to 6).
2. An ablation, in simulation, of an agent that combines tracking drift, inferring which hidden source matters,
   planning, and rechecking old answers, in worlds where actions have lasting effects (section 5).
3. A comparison of learners for choosing language models, in which testing calls
   are paid for and simple habits, such as "test once, then commit", are rivals (section 6).
4. A test on real sales, where the method lost as we had forecast (section 4).

We claim no new algorithm and prove nothing about the method. Section 2
lists what each part is a version of.

## 2. Related work

**Tracking change at an unknown rate.** Our method keeps, for each action, a bank of
Kalman filters (running estimates that weigh each new outcome against what is already known) that differ in assumed drift, that is, in how fast the truth is taken to change. It serves the one that has predicted best. Banks of filters
are due to Magill [1965]; dynamic model averaging [Raftery et al. 2010] averages over
models under one fixed forgetting factor. Its authors also suggest, without trying it, running a small grid of forgetting factors as if they were models. That is our bank, except that we serve the best rate where they would average. For bandits, Xu et al. [2013] combine Thompson sampling (choosing by a random draw from what is believed) with dynamic models and study decay rates;
Urteaga and Wiggins [2018] use sequential Monte Carlo for changing rewards and average over unknown dynamics (on their one real data set, news clicks, the version that expects change did no better than the one that does not); Gornet and Sinopoli [2024] learn a predictor for linear Gaussian rewards with
unknown dynamics; Werge et al. [2026] give weighted Bayesian posteriors for linear contextual bandits, with the forgetting rate set from a known amount of change; in their simulations, exploring by random draws had far less regret than optimism, which favours options that are still uncertain.
Our main rival, discounted LinUCB, is due to Russac et al. [2019]. They tune its forgetting from a known horizon and amount of change; later papers report a flaw in the proof and a weaker rate [Wei and Luo 2021; Werge et al. 2026].
Not having to know the rate has been treated
with guarantees (proved limits on regret) by Cheung et al. [2019] (a sliding window whose length a second bandit chooses, at a rate short of optimal) and Wei and Luo [2021] (a black-box reduction with the optimal rate for bandits, and no experiments), and
by Gerogiannis et al. [2026a] (DAL: any stationary bandit plus a change detector). DAL's guarantee is for abrupt changes that lie far enough apart, and its authors report the best results on nine real data sets. A longer version [Gerogiannis et al. 2026b] adds conditions for drifting environments and a forced exploration steered by the bandit, which its authors find better. We learned of it late and have not run it. It may be stronger than what we compare with.
Besson et al. [2022] combine a detector with forced exploration, tested on synthetic data.

**What to recheck.** We value a retry by the expected improvement of the
decisions it will inform, over a limited horizon. That is a knowledge-gradient rule [Ryzhov et al. 2012], itself an instance
of the value of information [Howard 1966]. Ryzhov et al. treat rewards that stay fixed, with known noise; applying the rule to rewards that drift is our adaptation, without their convergence results. That information which soon loses its use should be sought less is the central idea of
predictive sampling [Liu et al. 2023], which has a regret bound; ours has none. Their experiments take the dynamics as known and leave learning them to future work; ours estimates them.
Retrying every option now and then whatever its value, as our repaired method does (section 4), is called forced exploration, which Besson et al. [2022] also use.

**Agents in changing worlds.** Doya et al. [2002] keep a fixed number of models and blend their actions by how well each predicts; they cite control work from 1995 that switches to the best predictor. Da Silva et
al. [2006] use only the best model and add one when none predicts well; they report that it does worse when changes come quickly. Alegre et al. [2021] add change detection designed to bound false alarms, and return to an earlier model when its context recurs. Nagabandi et al. [2019] add and recall neural models, trained beforehand to adapt fast, without being told when the task changes.
Feng et al. [2022] and Zhang et al. [2024] combine causal structure with adaptation, which is the nearest to our combined agent. Zhang et al. learn a graph implicitly inside a neural policy and do not check it against the true causes; our agent chooses among three named candidates, a far smaller problem. We
have not run any of these.

**Choosing language models.** RouterBench [Hu et al. 2024], CARROT [Somerstep et al. 2025] and LLMRouterBench [Li et al. 2026] provide data, and results that disagree. On RouterBench's main tasks, its authors found that no router they trained to predict the best model
significantly beat a mixture of single models that ignores the question; on its retrieval questions all did. Somerstep et al. blame the data set: on their own, SPROUT, trained routers clearly beat that mixture. There they match the best model's accuracy at a fraction of its cost, but do not exceed it. ParetoBandit
[Taberner-Miller 2026] forgets geometrically and paces a budget; OrcaRouter [Bao et al. 2026] starts a bandit from offline
tests of every model, as our learners in section 6 do. Li et al. report that several recent
routers, a commercial one among them, fail to reliably beat the best single model, while the best routers gain up to 4% in accuracy or save up to 32% of cost. The routers in the three benchmark papers are trained offline, CARROT's on every model's answer to each training question. Our learners see only the answers they pay for. That they mostly stayed below the best single model agrees with the sceptical results and does not contradict CARROT's.

**Strong simple baselines.** Bietti et al. [2021] found a greedy method
close behind the best contextual bandit on over 500 datasets, though further behind when every method was tuned to each dataset. Uniform exploration mostly hurt, a warning for forced retries like ours. All the datasets were stationary, which they call a key limitation.

**Whether adapting pays.** Žliobaitė et al. [2015] treat adaptation as an investment whose gain must exceed its cost. Regol et al. [2025] forecast the performance of a model
to decide whether to retrain it. Dasari [2026] found, over 3,933 runs, that no retraining policy beat never retraining by a practical margin when the model already learns from every sample. Vaquet and Hinder [2026] found that under mild drift
false alarms and needless updates do harm. What we observe in sections 4 and 6 agrees with them.

**Ordering under changing demand.** Chen et al. [2025] detect changes in demand and restart, also when sell-outs hide it. Hong et al. [2026] order one product with the data that we use, by predicting or generating demand from context.

## 3. Method and rules of evaluation

**Drift.** For each action we keep nine filters, one for each assumed drift rate. Each estimates the effect
of the state, or of several context numbers, on the outcome. Rates are scored by how probable they had made each new outcome (one-step predictive likelihood). An unchecked answer
is assumed to go stale at no less than a minimum rate; this widens its uncertainty and leaves the answer alone.

**Probing.** An action other than the current best is retried if its expected value of information, over a
short batch of trials and the last few states seen, exceeds what the retry gives up.

**Full agent.** The agent of section 5 also infers which of several watched sources drives the
state, and plans by dynamic programming over the learned effects.

**Rivals.** LinUCB fits a linear model to each option and chooses the one with the highest optimistic estimate. *Discounted* LinUCB gives old outcomes less weight, and *sliding-window* LinUCB drops them.
Each has a setting for how fast it forgets, and results depend on it. A setting chosen *in hindsight* is the one that turned out best on the test data itself, which no user could have known.

**Rules.** For each experiment, hypotheses, seeds, settings and the decision they lead to were committed to version
control before evaluation. In the committed comparisons, seeds or data used for tuning were not used for testing, and each real data set was used as a
test once. Checks made afterwards do not have that separation: a rival given its best setting on the test data (Tables 2 and 3, section 6), and the
repaired rule of experiment 41, which met data already used. They are marked where they appear. Differences are paired by seed, block or stream, where a block is a stretch of time and a stream is a sequence of questions. We give bootstrap 95% confidence intervals (CI) and p-values from permutation tests, corrected within an experiment
for the number of comparisons by Holm's method. "Not worse" means that the interval excludes a loss of 10%, or 0.5 points in section 6.
In experiment 48 the margin is 5%.

**Intervals.** The intervals we committed to divide a resampled *difference* by the rival's *observed* mean. With few units and a rival whose regret varies a lot, they can pass -100%, which no ratio of regrets can.
For the real networks, where this happens, we reran the players and give a second interval that resamples both methods together (10,000 draws). The rerun repeated every committed interval to within 0.1 points. Both
intervals exclude zero in the same comparisons. One verdict would change: in experiment 38 "not worse" by the 10% margin held against one LinUCB with an upper limit of 9%, and the second interval ends at 12%. Verdicts and p-values in the text are the committed ones.
Commits, failures and corrections are in the repository. They were not registered with a third party. Experiment 45, a correction, has its plan and results in one commit.

**Changes to the method.** We changed the method after failures, so Table 1 follows a line of methods and says which version was used:

- *Predecessor:* watches each option for sudden changes and then relearns it.
- *Drift tracker:* the bank of filters above, which replaced it. From experiment 35 on, unchecked answers also go stale.
- *First repair* (experiment 38): one extreme outcome can teach only a limited amount, and a retry is valued over its next 60 choices instead of 20.
- *Second repair* (experiment 43): options are also retried after a bad surprise and within a small budget, as described in section 4.

Within an experiment nothing
was changed after evaluation began, except for reruns after bugs, which are recorded.

## 4. Results outside the first simulator

**Table 1. Regret of our method relative to its rivals.** Negative is better for ours. Bold: the rival had less.

| where | our method was | rival | difference [95% CI as committed] | [95% CI of the ratio] |
|---|---|---|---|---|
| first simulator, linear and nonlinear (exp. 33) | predecessor | discounted LinUCB | -42%, -81% | |
| three other simulated domains (33) | predecessor | the same | **+28%, +58%, +113%** | |
| generated domains, first redesign (34) | drift tracker | the same, retuned | -10% [-17, -1], not significant | |
| generated domains, ten kinds, four of them new (35) | tracker, unchecked answers go stale | the same | -20% [-22, -18] | |
| real network links in one region (37) | the same | LinUCB, setting named in our hypothesis | -30% [-43, -18] | [-38, -20] |
| real network links in one region (37) | the same | LinUCB, second setting | **+49%** [30, 69] | [30, 68] |
| real routes between regions, revised (38) | first repair | LinUCB, two strongest | -38% [-85, 4], -34% [-88, 9], not significant | [-68, 6], [-67, 12] |
| routes between four other regions (42) | first repair | the same two | -14% [-57, 40], **+2%** [-37, 59], not significant | [-48, 42], [-35, 60] |
| routes between four more regions, second repair (43) | second repair | the same two | -68% [-104, -34], -62% [-112, -21] | [-75, -54], [-72, -38] |
| routes between independent networks, nothing retuned (44) | second repair, frozen | the same two | -32% [-48, -17], -34% [-53, -17] | [-60, -15], [-62, -18] |
| fresh food in 179 shops (48), *cost instead of regret* | second repair | fading average (LinUCB, retuned) | **+6%** [6, 7] | |

![Figure 1: regret of our method relative to each rival, with 95% intervals](figure1.svg)

*Figure 1. The results of Table 1, one row per rival. For the real networks the lines are the intervals of the ratio. The last row is cost, not regret.*

*In the first simulator the nonlinear comparison favours our method, which is told the form of the response. The first two rows of the table test
a change-detecting predecessor, the others the drift tracker.*

**New simulated domains** (exp. 33 and 34). The loss in the new domains had a plausible cause: the predecessor looked for sudden changes, and the new domains drift all the
time. Told that nothing drifts, the redesigned method had almost three times the regret (exp. 34), which supports this.

**Real network links** (exp. 37). The data are response times measured within Amazon Web Services (AWS); later experiments use routes between its regions. The task is to choose the fastest link or route. Two settings of LinUCB, both chosen in simulation, differed by a factor of two on real links. Our hypothesis named the
weaker one and passed. The other was a planned secondary comparison and reversed the verdict. Our rule allowed us to claim a win, but we did not.
In simulation our method had beaten that same setting by 29%.

The good methods on network links differ by under 1% of latency. Where every option can be measured at once, using last hour's
best beat all learners. On randomised video clicks, the other real data of experiment 37, our method had the lowest
average loss but was significantly better than only one of six rivals.

**Published rivals** (exp. 42). GLR-klUCB [Besson et al. 2022] and DAL [Gerogiannis et al. 2026a] both watch for a change and start again when they detect one. GLR-klUCB was run in its author's package, DAL in our rebuild,
since we found no code. GLR-klUCB was tuned on our development data, separately for simulated domains and real routes. DAL has the settings its authors state, except where marked.

**Table 2. Regret of our method relative to published rivals** [95% CI as committed]; for real routes also {95% CI of the ratio}.

| tested on | rival | settings chosen beforehand | rival's best setting on the test data |
|---|---|---|---|
| simulated domains, nine kinds of change | GLR-klUCB | -46% [-52, -41] | -45% [-51, -39] |
| | DAL (rebuilt), as stated | -58% [-65, -52] | |
| | DAL (rebuilt), our extension | -43% [-48, -39] | -11% [-18, -5] |
| | discounted LinUCB | -31% [-39, -24] | -17% [-23, -10] |
| real routes | GLR-klUCB | -75% [-119, -38] {-86, -54} | -13% [-43, 31] {-42, 32} |
| | DAL (rebuilt), as stated | -25% [-47, -5] {-44, -6}, p = .07 | -6% [-39, 41] {-41, 39} |
| | discounted LinUCB | +2% [-37, 59] {-35, 60} | +16% [-30, 81] {-28, 89} |

*In simulated domains, regret is taken as a share of random play's. By mean regret instead, the lead over LinUCB in hindsight is 16%, not 17%.*

**A correction to DAL** (exp. 45). We first ran DAL with a detector far stricter than its paper recommends for practice, and reported leads of 40 and 36%, both significant. We noticed when we read
that paper in full (exp. 45). In their experiments the authors also let the detector watch the learner's own choices of options outside the set that is tried on purpose. In our tests every option is in that set, so this adds nothing, and
DAL as stated sees forced tries only. We also ran an extension of our own in which the detector sees every outcome. It did better in the simulated domains, where the table shows both, and far worse on real routes. The correction reuses the test data.

With settings chosen beforehand, our method leads both published rivals on both kinds of data, though over DAL on real routes not significantly. With the rival's best settings, no significant lead remains on real routes, so most of it was tuning.
In simulated domains, which we designed, the lead remains but falls to 11% over our extension of DAL.

**A defect.** The largest single loss on the new routes came from one five-day block. The best route was slow for a few minutes near the start; our method
left it and never tried it again, which the probing rule of section 3 was meant to prevent. A retry was valued by its next 60 choices, when a better route would have paid for days.

**The repair** (exp. 43) tries an option again soon after a bad surprise, then at doubling intervals, and retries every option within a small budget.
It was developed in simulation and frozen before four more regions were read. There it halved our method's regret (-47% [-64, -31]) and cost
nothing detectable in simulated domains (+2% [-1, 5]). The lead over LinUCB remained when that was tuned on the test data (-49% [-79, -22]; -40% [-71, -11] on the wider grid of exp. 46), and over DAL likewise
(-34% [-49, -19]; with DAL as stated, -37% [-89, -1], p = .22). This was the third set of routes, after two without a significant lead, and the method had been changed after each. Experiment 44, where nothing was changed, is therefore the better test. GLR-klUCB was not run there. The gain is about 0.3 ms on 134 ms.

**The repeat** (exp. 44) left AWS. RIPE Atlas anchors are small servers hosted by independent organisations. We used 65 pairs in 18 separate groups, for fifty days, with the group as the
unit. Eighteen is few, and one route of a third of a millisecond weighs heavily in the percentages. Our method was frozen; rivals were tuned on other anchors, where one had looked better than ours. We had expected ours to lose. It had 28% [11, 47] less regret than the
tuned LinUCB and 36% [14, 63] less than a tuned sliding window. Against DAL as stated, which did better than the version we had tuned, the lead of 26% [2, 51] is not significant (p = .12). With settings chosen on the test itself,
LinUCB and the sliding window were still 26 and 28% behind (p = .04). Without one very short route, whose percentages are extreme, these two leads are about 40% but not significant (p = .09). The lead comes from the 35 pairs in which the best route changes. In the other 30, a LinUCB with long memory was better in all but one. That the repair is what helped was not shown (-55% [-164, +12]; of the ratio [-89, +15]).

Because there are only eighteen units, we checked both leads over the three LinUCBs in other ways afterwards. They hold under a t-test (largest p = .023, not adjusted), Wilcoxon's test and bias-corrected intervals, and whichever unit is left out.

**Rivals that explore at random** (exp. 46). All the LinUCB rivals above explore by optimism, and in the simulations of Werge et al. [2026] randomised versions did much better. We ran two on top of our discounted LinUCB,
after Kim and Tewari [2020]: one draw for each action, and one shared by all. In simulated domains, on new seeds, ours had 21 to 24% less regret than either, and on the route data of experiments 43 and 44, used before, 44 to 75% less.
With their best settings on the test data the leads over the better style were 18 to 41%, all significant. (Each rival is the mean of five runs with separate random draws. We had first given all worlds the same draws, which an automated review noticed; no conclusion changed.) Randomising was never shown to be better than optimism here. Our worlds have few actions and at most one number of context, theirs many, so this does not contradict them.

**Where every option can be judged, partly by a guess** (exp. 48). How much of a fresh product should a shop order each day? We replayed the sales of 498 products in 179 shops that nobody here had looked at, on days when the shop itself did not sell out, at prices for waste and shortage that we assumed.
If a method's own order sold out, larger orders were judged by a guess about the missed demand. The guess was chosen on other shops, where demand was known, and was open to all learners. Nothing was then left to explore, and only forgetting was compared.

As we had forecast, our method lost. It cost 6.1% [5.7, 6.5] more than a fading average (recent days count most) with one fixed memory, and was cheaper in 1% of shops. Following demand paid: quick rules cost 33 to 44% less than the first month's order kept throughout. Learning how fast to follow it did not pay. Against the memory
that LinUCB had on our routes, ours would have won by 12.5%.

## 5. The combined agent, in simulation

We simulated two worlds in which actions have prices and lasting effects: keeping stock and maintaining a machine. One of three watched sources also
pushes the state, and hands over midway. The effects of actions change by drift, jumps or outages.

**Table 3. Regret, percent of what random play loses** (40 seeds; mean of six cases: two worlds, three kinds of change).

| | regret | cost of removing it [95% CI] |
|---|---|---|
| **full agent** | **5.6** | |
| no planning | 64.8 | 59.2 [56.1, 62.6] |
| no rechecking | 22.0 | 16.4 [11.2, 22.6] |
| no drift tracking | 16.9 | 11.3 [9.7, 12.9] |
| no source inference | 9.1 | 3.5 [2.7, 4.3] |
| regression on all readings, same planning | 8.9 | |
| the same, best setting chosen on the test seeds | 7.6 | |

In versions where a part should be useless, having it cost under a point. We built these
worlds so that each part could matter, so the table does not show that
real problems need them. In stock-keeping with drift or jumps the plain regression did as well.

## 6. Choosing language models

A question arrives, a model is chosen, and only that model's score and cost are seen. Worth is the answer's score minus its cost, weighted by how much cost matters, in points of 100. All learners read the same six numbers per question, derived from its words on separate data. Two kinds of change are simulated on
real answers: the best model declines for a while, or becomes five times dearer.

**Table 4. Our method's lead, in points** [95% CI].

| test data | rival | lead |
|---|---|---|
| RouterBench, 36,497 questions (39) | LinUCB, nothing changes | +0.32 [-0.65, +1.55] |
| | LinUCB, simulated change | +2.44 [+1.80, +3.18] |
| LLMRouterBench, 23,423 (40), all kinds | ParetoBandit's learner | +0.59 [+0.32, +0.87] |
| | LinUCB that learns its forgetting | +0.62 [+0.19, +1.08] |
| R2-Bench and EmbedLLM, 60,471 (41) | test once, then commit; real answers only | +0.49 [-0.24, +1.30] |
| | the same, with simulated change | +2.77 [+1.82, +3.68] |
| | running average from 20 samples; real answers only (follow-up) | +0.28 [-0.23, +0.90] |
| | the same, with and without simulated change (follow-up) | +0.50 [+0.06, +1.07], p = .20 corrected |
| | LinUCB that learns its forgetting, all kinds | +0.41 [+0.13, +0.71] |

- The lead over other learners is small. In experiment 40 it was largest where nothing
  changed, so tracking change is probably not its cause.
- With settings chosen in hindsight, a LinUCB that forgets faster was level in experiment 39, and one that learns its forgetting was level in
  experiment 40. In experiment 41, the lead over the latter was no longer significant when both started from the same sample.
- Our first "test again now and then" rule was 0.9 points behind. An automated code review
  noticed that it ignored answers it had paid for. The repaired rule, tuned on development data, keeps the model with the best running
  average, forgets 0.5% a step, never tests again and never reads the question. It is not significantly behind our method. The test data had
  been used once by then, so this corrects a rival and is not a fresh test.
- In experiments 40 and 41 every learner stayed below the best single model in hindsight, over 2000 and 3000
  questions. In experiment 39, two learners passed it on average over all 36,497 questions.
- ParetoBandit's learner was rebuilt from the paper, without the parts that keep spending within a budget and start it from past data. The author's own code for the learner scored the same on
  these streams (56.23 and 56.21). This is not a comparison with the whole system.

## 7. What we learned about evaluating

1. **Test outside your own simulator early.** Thirty-two experiments in our own simulator had internal controls, corrections and
   replications, and no outside rival that explores. The first such rival reversed the result.
2. **Name the strongest simple rival, and more than one setting of it.** One of our hypotheses passed because it named the weaker. In experiment 48 the rival's setting from an earlier experiment would have turned a loss of 6% into a win of 12.5%.
3. **Include the simplest practice from the start.** We added "test everything once and commit" only in experiment 41, and a properly built running average after that. Our lead over either on real answers was not significant.
4. **Also give rivals their best settings in hindsight.** This is unfair to one's own method, but it shows how much of a lead is tuning: on the routes of experiment 42, nearly all of it (Table 2); on those of 43, about two fifths.
5. **A committed decision rule can be too generous.** In experiment 37 we did not make a claim that our rule allowed.
6. **Have rivals reviewed as carefully as your own method.** A weak rival is easy to miss, because its failure looks like our success. This happened twice: with the running average, found by an automated reviewer, and
   with DAL, found when we read its paper in full instead of searching it. Both corrections shrank our lead.
7. **Repeat encouraging results.** In experiment 38 our method had a third less regret than LinUCB on real routes, which was not significant. On the next four regions the lead was gone, and we found the defect. After its repair the lead was significant,
   and it held on other networks with nothing retuned.

## 8. Limitations

- One project, one line of methods, one team that also built most of the simulators. The lessons in section 7 come from this one case.
- The simulated domains favour what we thought of. On real data, change was observed in the network links and in sales; for language models it was simulated, and
  call costs in experiment 41 were estimated.
- Choices between experiments were adaptive. Corrections cover each experiment, not the whole sequence.
- Not run: the published agents of section 2, Cheung et al.'s bandit over bandit, Wei and Luo's reduction, predictive sampling. Randomised rivals were run on simulated domains and network routes (section 4), not on language models. DAL was run only in our rebuild, as stated and with an extension of ours. At
  the exploration rate its authors state, forced tries are not repeated within our horizons. In experiment 37, Besson et al.'s method was our adaptation; in experiment 42 it was the author's code.
- The routes of experiments 38, 42 and 43 come from one provider and the same dates. Experiment 44 repeats the last lead on other networks, but it is latency again.
- Short records, but for the shops: 18 to 20 blocks or groups of network data, 10 blocks of clicks, 10 to 17 streams of questions.
- Experiment 48 has one retailer, assumed prices and the quieter days only, and assumes that demand does not depend on the order. Chen et al.'s method, which we rebuilt, did badly there, but it starts from the largest order and has under 600 days, so this says little about the method itself.
- We have no proved limit on our method's regret.

## 9. Conclusion

Our adaptive method beat its rivals in the simulator where it was built, lost to them elsewhere, and was redesigned and repaired twice. It then had significantly less regret than LinUCB on network routes and again on independent networks, a gain of fractions of a millisecond. For language models it had a small lead over good learners and no
demonstrated one over a running average. In ordering fresh food it lost to a fading average.

Its clearest gains came where only the chosen option is seen and the best one changes now and then. Where the best rarely changed, or every option could be judged each time (in the shops partly by a guess), something simpler did as well or better. We saw this pattern in a few cases and did not test it as a rule. It agrees with earlier work on when
adapting pays (section 2).

## Reproducibility

Code, commits, seeds and outputs: the project repository, experiments 33 to 48 (47 was designed and not run). No third-party data or code is redistributed; sources are in
`docs/real-data.md`. The code is under the MIT licence. **[TODO]** Archive a release.

## Before submission [TODO]

- Predictive sampling, and a bandit over bandit, are the nearest relatives not yet run, with the newer DAL. Ask its authors for their code.
- **Authors, and a reader outside the project**, who reruns at least one table. Table 2's simulated rows need no data.
- **Disclosure.** Ask the venue first: some expect ideas, claims and results to come from people. The proposed text is the footnote on the first page.
- The two marked † (Howard 1966, Magill 1965) were not read: no copy we could open. Both are cited only for priority. Read them, or keep it so.

## References

Checked December 2026. No mark: main text read, appendices not. *: read in full with appendices, as text extracted from the PDF, so figures were not seen and some equations and tables were garbled. ‡: abstract, and as described by Werge et al. †: not read; the bibliographic record was confirmed through search results, from indexes, authors' pages or preprints.

- *Alegre, Bazzan, da Silva. Minimum-Delay Adaptation in Non-Stationary Reinforcement Learning via Online High-Confidence Change-Point Detection. AAMAS 2021. [arXiv:2105.09452](https://arxiv.org/abs/2105.09452)
- Bao, Tian, Zhang, Chen et al. OrcaRouter. 2026. [arXiv:2605.30736](https://arxiv.org/abs/2605.30736)
- Besson, Kaufmann, Maillard, Seznec. Efficient Change-Point Detection for Tackling Piecewise-Stationary Bandits. JMLR 2022. [arXiv:1902.01575](https://arxiv.org/abs/1902.01575)
- *Bietti, Agarwal, Langford. A Contextual Bandit Bake-off. JMLR 2021. [arXiv:1802.04064](https://arxiv.org/abs/1802.04064)
- Chen, Lyu, Yuan, Zhou. Learning When to Restart: Nonstationary Newsvendor from Uncensored to Censored Demand. 2025. [arXiv:2509.18709](https://arxiv.org/abs/2509.18709) (algorithms and case studies read, not the proofs)
- *Cheung, Simchi-Levi, Zhu. Learning to Optimize under Non-Stationarity. AISTATS 2019. [arXiv:1810.03024](https://arxiv.org/abs/1810.03024)
- Dasari. When to Retrain: An Empirical Study of Retraining Policies for Streaming ML Under Concept Drift, Budget, and Latency Constraints. 2026. [arXiv:2608.19488](https://arxiv.org/abs/2608.19488) (most read)
- *da Silva, Basso, Bazzan, Engel. Dealing with Non-Stationary Environments Using Context Detection. ICML 2006, 217-224.
- *Doya, Samejima, Katagiri, Kawato. Multiple Model-Based Reinforcement Learning. Neural Computation 14(6), 2002, 1347-1369.
- Feng, Huang, Zhang, Magliacane. Factored Adaptation for Non-Stationary Reinforcement Learning. NeurIPS 2022. [arXiv:2203.16582](https://arxiv.org/abs/2203.16582)
- Gerogiannis, Huang, Bose, Veeravalli. DAL: A Practical Prior-Free Black-Box Framework for Piecewise Stationary Bandits. ICML 2026 (a). [arXiv:2501.19401](https://arxiv.org/abs/2501.19401)
- Gerogiannis, Huang, Bose, Veeravalli. Detection Augmented Learning In Non-Stationary Bandit Environments. 2026 (b). [arXiv:2610.25782](https://arxiv.org/abs/2610.25782) (abstract and parts read)
- Gornet, Sinopoli. Restless Bandit Problem with Rewards Generated by a Linear Gaussian Dynamical System. 2024. [arXiv:2405.09584](https://arxiv.org/abs/2405.09584)
- Hong, Huang, Li. Contextual Decision Making: Predictive or Generative. 2026. [arXiv:2610.32584](https://arxiv.org/abs/2610.32584) (case study read)
- †Howard. Information Value Theory. IEEE Trans. Systems Science and Cybernetics 2(1), 1966, 22-26.
- *Hu, Bieker, Li, Jiang et al. RouterBench. 2024. [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)
- ‡Kim, Tewari. Randomized Exploration for Non-Stationary Stochastic Linear Bandits. UAI 2020. [arXiv:1912.05695](https://arxiv.org/abs/1912.05695)
- Li, Zhang, Guo, Wang et al. LLMRouterBench. 2026. [arXiv:2601.07206](https://arxiv.org/abs/2601.07206)
- Liu, Van Roy, Xu. Nonstationary Bandit Learning via Predictive Sampling. AISTATS 2023. [arXiv:2205.01970](https://arxiv.org/abs/2205.01970) (the extended version of June 2026 was read)
- †Magill. Optimal Adaptive Estimation of Sampled Stochastic Processes. IEEE Trans. Automatic Control 10(4), 1965, 434-439.
- *Nagabandi, Finn, Levine. Deep Online Learning via Meta-Learning: Continual Adaptation for Model-Based RL. ICLR 2019. [arXiv:1812.07671](https://arxiv.org/abs/1812.07671)
- *Raftery, Kárný, Ettler. Online Prediction Under Model Uncertainty via Dynamic Model Averaging: Application to a Cold Rolling Mill. Technometrics 52(1), 2010, 52-66.
- *Russac, Vernade, Cappé. Weighted Linear Bandits for Non-Stationary Environments. NeurIPS 2019. [arXiv:1909.09146](https://arxiv.org/abs/1909.09146) (discounted LinUCB)
- Regol, Schwinn, Sprague, Coates, Markovich. When to Retrain a Machine Learning Model. ICML 2025. [arXiv:2505.14903](https://arxiv.org/abs/2505.14903) (method and conclusions read)
- Ryzhov, Powell, Frazier. The Knowledge Gradient Algorithm for a General Class of Online Learning Problems. Operations Research 60(1), 2012, 180-195.
- *Somerstep, Polo, de Oliveira, Mangal et al. CARROT: A Cost Aware Rate Optimal Router (SPROUT data). 2025. [arXiv:2502.03261](https://arxiv.org/abs/2502.03261)
- Taberner-Miller. ParetoBandit. 2026. [arXiv:2604.00136](https://arxiv.org/abs/2604.00136) (method and set-up read)
- Urteaga, Wiggins. Sequential Monte Carlo Bandits. 2018. [arXiv:1808.02933](https://arxiv.org/abs/1808.02933)
- Vaquet, Hinder. Does Better Drift Detection Always Yield Better Models? An Empirical Study on Stream Learning. 2026. [arXiv:2611.37631](https://arxiv.org/abs/2611.37631)
- *Wei, Luo. Non-stationary Reinforcement Learning without Prior Knowledge: An Optimal Black-box Approach. COLT 2021. [arXiv:2102.05406](https://arxiv.org/abs/2102.05406)
- *Werge, Wu, Akgül, Kandemir. Weighted Sequential Bayesian Inference for Non-Stationary Linear Contextual Bandits. UAI 2026. [arXiv:2307.03587](https://arxiv.org/abs/2307.03587)
- Xu, Yu, Turner, Regan. Thompson Sampling in Dynamic Systems for Contextual Bandit Problems. 2013. [arXiv:1310.5008](https://arxiv.org/abs/1310.5008)
- *Zhang, Li, Yang, Lu. Tackling Non-Stationarity in Reinforcement Learning via Causal-Origin Representation. ICML 2024. [arXiv:2306.02747](https://arxiv.org/abs/2306.02747)
- Žliobaitė, Budka, Stahl. Towards Cost-Sensitive Adaptation: When Is It Worth Updating Your Predictive Model? Neurocomputing, 2015. [preprint](https://centaur.reading.ac.uk/38834/1/NEUCOM-D-13-01447R2.pdf)

Data: KuaiRand ([arXiv:2208.08696](https://arxiv.org/abs/2208.08696)); R2-Bench ([arXiv:2602.02823](https://arxiv.org/abs/2602.02823)); EmbedLLM ([arXiv:2410.02223](https://arxiv.org/abs/2410.02223)); RoutingCompendium ([data](https://huggingface.co/datasets/Wikit/RoutingCompendium-perf)); [FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT) (CC BY 4.0); CALM (see `docs/real-data.md`); [RIPE Atlas](https://atlas.ripe.net/) anchor measurements, July and August 2025, used under its terms (research; commercial use needs the RIPE NCC's permission).
