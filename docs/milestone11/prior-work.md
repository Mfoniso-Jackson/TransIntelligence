# Earlier work on measuring whether adapting pays

30 December 2026. For work package 2: is [experiment 49](research-proposal.md) new?

**Partly at best. It must not be presented as a new idea.** Two searches and a few abstracts are not a review, so "we did not find" below means only that.

| Paper | What I read | What it does | What that leaves |
|---|---|---|---|
| *Offline Policy Evaluation as a decision support tool for designing Adaptive Experiments*, [2609.30273](https://arxiv.org/abs/2609.30273) | abstract | from logged A/B tests, estimates which adaptive policies would have beaten a fixed one, and finds little benefit without heterogeneity | **the closest.** It is about adapting to context. The abstract does not mention change over time |
| Mahadevan and Mathioudakis, *Cost-Effective Retraining*, [2310.04216](https://arxiv.org/abs/2310.04216) | abstract | weighs the price of retraining against that of a stale model | decides *when*, during use; not whether adapting is worth setting up |
| *When to Retrain*, [2608.19488](https://arxiv.org/abs/2608.19488) | abstract | 3,933 runs: with a model that learns from each sample, no retraining policy beat never retraining by a practical margin | agrees with experiment 48: ordinary forgetting is enough |
| *Retrain, Alert, or Rollback?*, [2611.02251](https://arxiv.org/abs/2611.02251) | abstract | a state machine with three responses, a protocol fixed beforehand, and no overall win | **close to our specified monitor** of assumptions |
| Chen, Lyu, Yuan and Zhou, [2509.18709](https://arxiv.org/abs/2509.18709) | algorithms, case studies, description of the experiments; not the proofs | detect and restart for the newsvendor | rebuilt as a rival in 48. The paper names no code |
| Hong, Huang and Li, [2610.32584](https://arxiv.org/abs/2610.32584) | the case study | orders one product in up to 50 stores of the same data | the benchmark data is not new. They read 20% sell-outs for their product and fill them with a model |
| Krishnamurthy et al., [2102.13240](https://arxiv.org/abs/2102.13240) | **not read yet** | - | needed only before the monitor is built |

Not found: a test, with a placebo, of whether *change over time* in a record could be exploited at all.

## What this means for experiment 49

- Its question is a narrower case of one already asked. The paper closest to it has to be read in full first.
- Experiment 48 showed that our placebo gives luck too much room, so the measure needs repair before it is used to decide anything.
- **Recommendation: finish the paper first.** 49 is worth running only as a modest follow-up.
