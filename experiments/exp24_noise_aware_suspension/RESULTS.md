# Experiment 24 results: noise-aware suspension

Ran: `PYTHONPATH=. python experiments/exp24_noise_aware_suspension/run.py`
(2 min on 4 cores) and `calibration.py`. Complete output: `output/`.

**In short.** The governor no longer throws away a good model during a
burst of noise: regret there falls by 73 to 94%. It keeps what suspension
gains after a severe change. The rule is now the governor's default.

## Hypothesis

Fixed, with the margin and the setting, in a commit made before evaluation:

- **H1.** In noise bursts the new rule gives lower regret than the old one.
- **H2.** After real change it is not materially worse: the upper end of
  the 95% interval of the difference is below 10% of the old rule's regret.
- **H3.** After abrupt severe change it still beats never suspending.

## Background

Experiment 21's ablation traced the governor's whole loss in noise bursts
to suspension: when recent errors were grossly too large it stopped using
the model and acted at random. It looked only at the size of the errors.

## Methodology

When an action's effect has changed, the model misses the same way each
time that action is repeated. Louder noise misses either way. So the new
rule also requires a sign-flip test on the errors since the estimated
onset: are each action's errors more one-sided than coin-flipped signs
would be? The test (`consistent_error_p_value`) assumes noise is
symmetric, not that its size is known or constant. Randomisation tests go
back to Fisher (1935). Its use here is an engineering choice.

Environment and decision rule are experiment 21's. The level, 0.05, was
chosen on seeds 1000-1011. Evaluation uses seeds 100-119, because the
problem was found on 0-19.

## Baselines

The old rule (error size only, experiment 21's governor); never
suspending; the calibrated CUSUM reset, experiment 21's strongest baseline.

## Variables

Independent: suspension rule, scenario, environment. New scenarios: a
long burst (150 trials), a loud one (noise x12) and a sign flip hidden
inside a burst. Controlled: everything else.

## Metrics

Cumulative regret (primary), and experiment 21's secondary metrics.

## Results

Mean regret, 20 seeds (linear \| nonlinear).

| | new rule | old rule | never suspends | calibrated reset |
|---|---|---|---|---|
| stationary | 19 \| 18 | 19 \| 18 | 19 \| 18 | 46 \| 26 |
| noise burst | **39 \| 21** | 221 \| 76 | 28 \| 18 | 380 \| 181 |
| long burst | **45 \| 24** | 719 \| 224 | 28 \| 20 | 423 \| 248 |
| loud burst | **39 \| 25** | 340 \| 116 | 25 \| 20 | 517 \| 312 |
| abrupt severe | 620 \| 256 | 625 \| 234 | 908 \| 395 | 826 \| 198 |
| gradual severe | 939 \| 302 | 939 \| 302 | 962 \| 302 | 1602 \| 335 |
| recurring | 1502 \| 416 | 1499 \| 439 | 1991 \| 553 | 2191 \| 555 |
| delayed feedback | 1145 \| 381 | 1118 \| 374 | 1608 \| 521 | 1458 \| 360 |
| sparse feedback | 3034 \| 1237 | 2773 \| 1207 | 4130 \| 1678 | 13079 \| 3016 |
| change in burst | 783 \| 321 | 762 \| 345 | 1251 \| 556 | 922 \| 268 |

## Statistical analysis

Paired by seed, permutation p-values Holm-adjusted over all 60 comparisons.

- **H1: supported** in all six burst settings (p = .0012 each).
- **H2: shown in 9 of 12 settings.** Not shown under linear sparse
  feedback (+9.4%, limit 15.8%), nonlinear abrupt severe (+9.4%, limit
  25.6%) and nonlinear recurring (-5.4%, limit 12.1%). No difference from
  the old rule is significant, but with sparse feedback a real cost is
  likely (+261 [106, 438] uncorrected).
- **H3: supported** in both environments (-289, p = .001; -139, p = .008).

Against the calibrated reset, the new rule is better in 8 of 20 settings,
worse in none and inconclusive in 12.

## Limitations

- The rule needs repeated actions before it can tell noise from change,
  so it reacts later when outcomes are scarce. That is the sparse-feedback cost.
- One-sided noise would look like a change.
- It addresses suspension only. Abrupt mild change, where experiment 21's
  governor also lost, does not involve suspension and was not re-tested.
- **False revisions were higher than experiment 21 reported**: 0.15 to
  0.20 per run in bursts, and 0.15 when nothing happened, against 0 to
  0.05 there. The old rule shows the same on these seeds, so the change
  of rule is not the cause. The calibrated reset made about 1.1 in
  bursts. Pooling both sets, roughly 0.1 per run is the fairer figure.

## Interpretation

How large an error is says that something is wrong. Which way it points
says whether the model is to blame. The governor already separated these
when diagnosing and when promoting challengers, but not when suspending.

## Future experiments

- Pool evidence across actions through a model of the change, to react
  sooner when outcomes are scarce.
- Bursts of skewed noise, and noise confined to some states or actions.
