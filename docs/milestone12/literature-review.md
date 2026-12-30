# 5. Literature: is adapting worth it?

30 December 2026. Continues [prior-work.md](../milestone11/prior-work.md). **How far each paper was read is stated.** *Full*: main text. *Parts*: the sections named. *Excerpt*: search results or abstract only, so nothing is concluded from it alone.

## Closest to experiment 49

**Žliobaitė, Budka, Stahl, [Towards cost-sensitive adaptation](https://centaur.reading.ac.uk/38834/1/NEUCOM-D-13-01447R2.pdf), 2015** (*full, except the final sections*)
- Question: when does adapting a predictor pay for itself? Method: return on investment, gain in accuracy divided by the cost of computing, labels and lost opportunity, compared with a model that never changes; used offline to choose a strategy and its frequency, and online to watch the benefit.
- Set-up: one chemical production process. Assumes that gain and cost can be put in one currency.
- Finding: adapting paid, but not at every step. Limits: one data set, no uncertainty around the return.
- **To us: this is RQ1 to RQ3, eleven years ago.** Open: how well a return measured on a short past predicts the next period.

**Regol et al., [When to retrain a machine learning model](https://arxiv.org/abs/2505.14903), ICML 2025** (*parts: method, conclusion, limitations*)
- Question: retrain now or keep the model, given a cost? Method: forecasts future performance from a few offline steps and decides on a quantile of the forecast. A bound on the number of retrains can show whether retraining is worth considering at all.
- Seven data sets; robust to a wrongly stated cost. Limit named by the authors: evaluated within each data set, transfer is future work.
- **To us: RQ2 and RQ3 with uncertainty. The natural rival.** Open: choices with partial feedback; transfer (RQ6).

**Chandak et al., [Towards Safe Policy Improvement for Non-Stationary MDPs](https://arxiv.org/abs/2010.12645), NeurIPS 2020** (*parts: ideas, algorithm, limitations*)
- Question: when may a new policy replace the current one if the world drifts? Method: forecasts both policies' performance from counterfactual estimates, and switches only when the lower bound of one exceeds the upper bound of the other; separate data for choosing and testing.
- Assumes smooth change and logged action probabilities; fails at abrupt breaks, as the authors say.
- **To us: a guarded version of the same decision.** Open: short records, abrupt change.

**Ferreira Alves et al., [Offline Policy Evaluation as a decision support tool](https://arxiv.org/abs/2609.30273), 2026** (*full main text*)
- Question: from logged A/B tests, would an adaptive policy have been worth deploying? Doubly robust estimates on synthetic and three public data sets.
- No change over time, no switching cost, no check on later data. **To us: our question for context instead of time.**

**Dasari, [When to Retrain](https://arxiv.org/abs/2608.19488), 2026** (*most*)
- 3,933 runs. With a model that updates on each sample, no retraining policy beat never retraining by a practical margin in 54 comparisons. Data sets were first screened, and three of five real ones had no headroom. **To us: "check the headroom first" is already practice.**

**Sadeghian et al., [Retrain, Alert, or Rollback?](https://arxiv.org/abs/2611.02251), 2026** (*parts: introduction, objective, limitations*)
- Continue, retrain, alert or roll back, on 13 streams against six rivals. The authors' hypothesis of a uniform win was **not** supported; with cheap retraining, retraining often won. **To us: nearly the decision layer the brief describes, with a sobering result.**

## Costs of adapting

- **Mahadevan, Mathioudakis, [Cost-Effective Retraining](https://arxiv.org/abs/2310.04216)** (*parts*): sets the price of staleness against that of retraining; parameters fitted on the past. The user must supply the price.
- **Vaquet, Hinder, [Does Better Drift Detection Always Yield Better Models?](https://arxiv.org/abs/2611.37631)** (*full*): under mild drift, false alarms and needless updates hurt. Change is not the same as loss.
- **Budjac et al., [The Noise Floor and the Memory Length](https://www.mdpi.com/2079-9292/16/1/132), 2026** (*parts: introduction, discussion, conclusions*): in a simulated scale for lorries, whether adapting beat a frozen model depended on the memory length. Asks authors to report the *recoverable error*. That needs a known noise floor; on real data it can only be bounded.
- **Zanotti, [retraining frequency in retail forecasting](https://arxiv.org/abs/2505.00356)** (*parts*): retraining less often, or not at all, kept accuracy and cost less.

## Choosing between methods over time

- **Giacomini, White, [Tests of Conditional Predictive Ability](https://econometricsociety.org/publications/econometrica/2006/11/01/tests-conditional-predictive-ability), 2006** (*excerpt*): tests whether present information says which forecast will do better, with a two-step rule for choosing.
- **Zhu, Timmermann, [Conditional Rotation Between Forecasting Models](https://ideas.repec.org/p/cpr/ceprdp/15917.html), 2022** (*excerpt*): conditions under which rotating among forecasts pays. **Their question is ours in econometrics. Must be read before any claim of novelty.**
- **MetaStream and [Micro-MetaStream](https://www.sciencedirect.com/science/article/abs/pii/S0020025521002322)** (*excerpt*): learn which learner to use as data change.
- **Bailey et al., [Probability of Backtest Overfitting](https://papers.ssrn.com/abstract=2326253)** (*excerpt*): how often the best rule on the past is below average afterwards.

## Unreliable assumptions, detection, value of information

- **Krishnamurthy et al., [Adapting to Misspecification](https://arxiv.org/abs/2102.13240)** (*introduction, related work*): notices when the model is wrong and returns to a safe policy.
- **Gibbs, Candès, [Adaptive Conformal Inference](https://arxiv.org/abs/2106.00170)** (*introduction*): keeps coverage under shift by adjusting online.
- **Shin, Ramdas, Rinaldo, [E-detectors](https://arxiv.org/abs/2203.03532)** (*abstract, introduction*): change detection with a bounded rate of false alarms and few assumptions. Our own checks have no such bound.
- **[AExGym](https://arxiv.org/abs/2408.04531)** (*introduction*): on real problems, simple non-adaptive designs are hard to beat.
- **Liu, Kuang, Van Roy, [A Definition of Non-Stationary Bandits](https://arxiv.org/abs/2302.12202)** (*introduction*): common definitions of change and regret can mislead.
- Bandits, value of information and discounting: see the paper's section 2.

## Not covered well

Meta-learning and safe policy switching beyond the above; label costs; anything behind a paywall. This is a targeted review, not a systematic one.
