# Adaptive model governance

> Can an agent govern the reliability and revision of its own models
> while balancing stability, adaptation cost and decision quality?

**Short answer: partly.** In the synthetic environments tested, governed
models are far more stable than the alternatives and recover old regimes
cheaply. `AdaptiveModelGovernor` beat a simple reset with a
well-calibrated detector in 13 of 24 settings and lost in 1
(experiment 27). `PerActionGovernor`, which revises each action
separately, beat it in 22 and lost in none (experiment 30), given the
right functional form.

**This holds only for the home environments.** In three new domains neither
governor kept its advantage ([experiment 33](../experiments/exp33_transfer/RESULTS.md)).

Mechanism: `transintelligence/meta_intelligence/controller.py` and
`per_action.py`. Unless it says otherwise, "the governor" below is the
former.
Evidence: experiments [21](../experiments/exp21_adaptive_model_revision/RESULTS.md),
[22](../experiments/exp22_active_model_investigation/RESULTS.md),
[23](../experiments/exp23_integrated_agency/RESULTS.md), [24](../experiments/exp24_noise_aware_suspension/RESULTS.md),
[25](../experiments/exp25_learning_to_investigate/RESULTS.md),
[26](../experiments/exp26_local_and_costly_revision/RESULTS.md),
[27](../experiments/exp27_local_and_priced_revision/RESULTS.md),
[28](../experiments/exp28_self_model/RESULTS.md),
[29](../experiments/exp29_long_lived_self_model/RESULTS.md),
[30](../experiments/exp30_per_action_governor/RESULTS.md),
[31](../experiments/exp31_learning_how_worlds_change/RESULTS.md) and
[32](../experiments/exp32_self_model_per_action/RESULTS.md). Experiments
21, 22, 23 and 25 used the governor's earlier suspension rule, and all
before 27 replaced the whole model at once.

## The mechanism

```
                    every few outcomes
                           |
                           v
                       diagnose
       healthy, random, /     \ gradual, abrupt,
       transient       /       \ misspecification
                      v         v
            keep, or refit     OPEN A CHALLENGE
            on this regime     the incumbent keeps serving (DEGRADED)
                               challengers: a model of the data since onset
                                            recalled retired models
                                            other functional forms, if allowed
                                      |
                   every model predicts each outcome before learning from it
                                      |
          evidence > log(K / alpha)   |   no winner in 150 outcomes
                 v                    |                v
       switch, or roll back <---------+------> reinstate the incumbent,
       old model RETIRED, not deleted          then wait before re-testing

  Meanwhile, if errors are grossly outside the claimed range and each
  action's errors lean one way: suspend exploitation and explore.
```

1. **Alarm is not diagnosis, and diagnosis is not replacement.** Each
   step needs more evidence than the last.
2. **Nothing is destroyed.** A replaced model stays available, and its
   predictions still cover actions the new one has not learned.
3. **Evidence is sequential.** The log likelihood ratio of challenger to
   incumbent accumulates over outcomes neither had seen. Under ideal
   conditions the chance of ever promoting a wrong challenger is at most
   `alpha`, however often one looks. The conditions hold only
   approximately, so measured false-revision rates are what to rely on.

4. **Only what changed is relearned.** At each fit, an action's older data
   is kept unless its newer data contradicts it.
5. **A price can be set.** Given a `RevisionValue`, the governor replaces
   a model only if that should repay its cost in the time left.

The parts are established theory. The combination is this project's
synthesis, close to existing multiple-model reinforcement learning and
concept-drift work (`docs/related-work.md` section 7a). No part is
claimed as new.

## What the experiments say

| Question | Answer | Evidence |
|---|---|---|
| RQ1. Do competing models beat destructive resets? | **Partly.** Yes against experiment 19's reset (7 better, 0 worse, 13 inconclusive). Mixed against a calibrated one (6, 2, 12) | Exp 21 |
| RQ2. Does calibration improve revision? | **Inconclusive.** Large mean gains under gradual and recurring change that do not survive correction | Exp 21, ablation |
| RQ3. Can it tell change from noise? | **Yes, here.** 0 to 0.05 false revisions per run in a noise burst (0.15 to 0.20 on fresh seeds), against about 1.1 for the calibrated reset and 20 for plain short-window challengers | Exp 21, 24 |
| RQ4. Does active investigation reduce unnecessary updates? | **Not answered.** Experiment 22 measured loss, not unnecessary updates. Weighing value cut probing cost in some settings, but never looking was best when little changed | Exp 22 |
| RQ5. Do versions and rollback preserve knowledge? | **Yes, when regimes recur.** Removing recall raises regret by 493 (p = .021) and 280 (p = .001) | Exp 21, ablation |
| RQ6. Does it carry across linear and nonlinear environments? | **Not fully.** False-revision control and recall do. The advantage over a calibrated reset does not | Exp 21 |

Further results:

- **Self-monitoring needs a good representation.** Structure inference
  and governance showed no detectable benefit alone but a large one
  together (interaction -6041, p = .004; experiment 23).
- **Revise only what changed.** This cut mean regret by 25 to 77% when
  one action changed (significant in 4 of 6 settings) and was never
  significantly worse. Telling the governor the price of a revision saved
  most when the price was high (experiment 27).
- **Not forgetting pays most when little has changed.** With one action
  changed, the governor had lower mean regret than the calibrated reset in
  all six settings, significantly in three (experiment 26).
- **The evidence test is insurance.** It pays once revisions cost
  something in the nonlinear environment (p = .0002), and inconclusively
  in the linear one (experiment 26).
- **Related doubts need one joint belief.** A single belief about which
  actions changed made investigation 50 to 68% cheaper in a world that
  does not change. Learning the rate and size of change added nothing
  measurable (experiment 25).
- **Calibrate detectors on settled errors.** Experiment 19's missed
  detections came from setting CUSUM's threshold on the errors of the
  first, barely determined fits (follow-up to experiment 21).

- **Revise each action separately.** `PerActionGovernor` had 49% (linear)
  and 35% (nonlinear) less regret than the governor over the earlier
  scenarios, and 73% and 64% less when changes are frequent. It was never
  significantly worse. Keeping old data shifted by the observed move helps
  when changes are constant moves, and costs 50% more regret in linear
  worlds where they are not (experiment 30).
- **Learn how the world changes, given time.** With `learn_moves=True` the
  governor infers from its own record whether changes are constant moves,
  and over long lives does about as well as the better fixed rule. In
  short linear runs learning costs 9%, so it is not the default
  (experiment 31).

## When to use it

| Situation | Suggested |
|---|---|
| Little or mild change expected | Do not adapt |
| The functional form is known, and actions can change separately | `PerActionGovernor`; with `keep_shifted=False` if changes are not constant moves, or `learn_moves=True` for a long life in a world whose changes are unknown |
| Clear changes, old regimes do not return, simplicity matters | Reset with a detector calibrated on settled errors |
| Regimes return, noise bursts, or late or sparse feedback | Governor |
| The functional form is in doubt | Governor, given alternative forms |

This rests on one family of synthetic environments.

## Known weaknesses

- Telling noise from change needs repeated actions, so suspension now
  reacts later when feedback is sparse. (Its harm in noise bursts was
  fixed in experiment 24: regret there fell by 73 to 94%.)
- Replacement takes about twice as long as with a calibrated reset.
- The evidence test does not lower regret when revisions are free.
- Under high noise in the nonlinear environment it loses to the
  calibrated reset, and under mild linear change to not adapting
  (experiment 27).
- When changes are frequent (every 200 trials) it answers only 56 to 63%
  of them before the next. A learner told what changed had 60 to 73% less
  regret (experiment 29).
- Refits that overturn old knowledge are not weighed against the price.
- Investigation still costs a little when nothing changes, and no policy
  tested can know in advance that it will not.

`PerActionGovernor` avoids most of these, but has its own:

- About 1.2 false revisions per noise burst, against about 0.1.
- It cannot compare functional forms, recall retired models or price a
  revision, and does not use the model registry.
- By default it is told, not taught, that changes are constant moves.

## Next

In three other domains (Phase 10, experiment 33) the governors' advantage
**did not carry over**, and discounted LinUCB beat them in all three. Those
domains change a little all the time, while the governors look for sudden
changes. `DriftingModelManager`, which expects drift, beat them at home and
away ([experiment 34](../experiments/exp34_expecting_drift/RESULTS.md)). With
one fix it also matched or beat discounted LinUCB in ten kinds of changing
domain ([experiment 35](../experiments/exp35_doubting_unchecked_answers/RESULTS.md)),
and is now the recommended manager. On real network data a differently tuned LinUCB did better (experiment 37);
with `outlier_limit=3` and `ShortLivedAnswers(60)` the manager was not worse
on new routes (experiment 38), and with `BoundedRechecks` better (experiment 43). Those settings are for one-step choices with
slow change and long-tailed noise, not for right-or-wrong outcomes. For those, and for contexts of several
numbers (`ContextForm`), `own_memory=0`, `least_doubt=3e-4` and
`prior_variance=1` did much better (experiment 39); for choosing AI models
`ShortLivedAnswers(5)`, `least_doubt=1e-3` and `prior_variance=0.1` are the
tested settings (experiment 40).

Phase 9 has had **three tests**. No self-model helped
`AdaptiveModelGovernor` enough to be adopted. On `PerActionGovernor` one
cut regret by 20% and 15% over long lives, and is adopted for use with it
([phase9-self-model.md](phase9-self-model.md)).
