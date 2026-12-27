# Experiment 21 results: adaptive model revision

Ran: `PYTHONPATH=. python experiments/exp21_adaptive_model_revision/run.py`
(about 2.5 min on 4 cores), plus `calibration.py`, `ablation.py`,
`misspecification.py` and `monitoring_signal.py`. The complete printed
output of each is in `output/`; the tables below are taken from it.

**In short.** The governor (E) beats never adapting, sliding windows and
plain parallel challengers in most settings with a real change. Against
the strongest baseline, a hard reset whose detector was fixed first, it
wins 6 of 20 comparisons, loses 2 and is inconclusive in 12. Its robust
advantages are far fewer false revisions and cheap recovery when an old
regime returns. Its clear costs are slower replacement of a model, and
losses under mild change.

## Hypothesis

Fixed before running on the evaluation seeds:

- **H1 (RQ1).** Keeping the incumbent while challengers are tested gives
  lower regret than a hard reset under regime changes.
- **H2 (RQ3).** It does so without more false revisions when nothing changes.
- **H3 (RQ5).** When a regime returns, recalling a retired model beats relearning.
- **H4 (RQ6).** The ordering holds in linear and nonlinear environments.

Expected null, from experiments 13 and 19: under mild shifts no adaptive
method need beat never adapting.

## Background

Experiments 13, 16 and 19 adapted by deleting all data at each detected
change. Experiment 19 measured the price of that and left a softer
transition untried. The mechanisms here are established: CUSUM (Page
1954), sequential likelihood-ratio testing (Wald 1945; Ville 1939),
prequential scoring (Dawid 1984). See `docs/related-work.md` section 7a.

## Methodology

`ScheduledRegimeEnv`: 1600 trials, a fresh scalar state each trial, six
actions. The effect of every action is multiplied by a schedule. Mild
change means x0.4, severe means a sign flip, both at trial 600; gradual
changes ramp over 500 trials; `recurring` flips every 400 trials;
`noise_burst` multiplies noise by 6 for 40 trials and changes nothing
else. All conditions see identical states, noise and feedback, share one
decision rule, and are given the environment's correct functional form.
Settings were chosen on seeds 1000-1011; results use seeds 0-19.

## Baselines

| | |
|---|---|
| A | Never adapts: keeps refitting on all data, never discards any |
| B 200, B 800 | Sliding window |
| C | CUSUM hard reset with experiment 19's detector settings |
| C recalibrated | The same with a detector calibrated on 200 settled residuals |
| D 200, D 800 | A challenger on recent data replaces the incumbent whenever its recent error is lower |
| E | The evidence-driven governor |
| oracle | Hard reset told the true change point. Not a baseline: a reference |

Calibration found that no single window wins (short ones are best under
severe change, long ones under stability), so two of each are reported.
*C recalibrated* was added because `monitoring_signal.py` showed
experiment 19's detector to be handicapped by its calibration. Beating
only the handicapped version would have been a hollow result.

## Variables

Independent: condition, scenario, environment (linear, or nonlinear with
a quadratic restoring force). Controlled: states, noise, feedback,
decision rule, functional form. Dependent: the metrics below.

## Metrics

Cumulative regret (primary); fraction of optimal decisions; prediction
RMSE over all actions; calibration (coverage error at one sigma); false
revisions; detection and adaptation latency; recovery time; cold-start
cost; regret early in each returning regime (knowledge retention);
number of revisions; rows fitted (computation). Investigation cost is
measured in experiment 22: nothing here is bought.

## Results

Mean cumulative regret, 20 seeds. Confidence intervals are in `output/main.txt`.

| linear | A | B 200 | B 800 | C | C recal. | D 200 | D 800 | **E** | oracle |
|---|---|---|---|---|---|---|---|---|---|
| stationary | 0.5 | 436 | 20 | 58 | 37 | 286 | 11 | **0.6** | 0.5 |
| noise burst | 0.7 | 579 | 52 | 355 | 356 | 352 | 41 | **195** | 0.7 |
| abrupt mild | 29 | 681 | 65 | 184 | 177 | 465 | 69 | **317** | 188 |
| abrupt severe | 9428 | 1763 | 5366 | 732 | 1055 | 1640 | 5563 | **501** | 394 |
| gradual mild | 27 | 664 | 64 | 290 | 342 | 496 | 56 | **314** | 403 |
| gradual severe | 10264 | 962 | 3166 | 1425 | 1864 | 854 | 3258 | **1126** | 3855 |
| recurring | 13957 | 4537 | 12999 | 8970 | 2020 | 4700 | 11150 | **1355** | 1226 |
| high noise | 9436 | 2549 | 5410 | 919 | 1089 | 2194 | 5552 | **1220** | 457 |
| sparse feedback | 12702 | 8165 | 12702 | 3285 | 12750 | 8635 | 12702 | **2624** | 2702 |
| delayed feedback | 10487 | 2686 | 6288 | 1391 | 1770 | 2639 | 6449 | **1056** | 1091 |

| nonlinear | A | B 200 | B 800 | C | C recal. | D 200 | D 800 | **E** | oracle |
|---|---|---|---|---|---|---|---|---|---|
| stationary | 5.8 | 113 | 23 | 50 | 12 | 74 | 18 | **5.2** | 5.8 |
| noise burst | 6.5 | 126 | 25 | 192 | 193 | 84 | 22 | **65** | 6.5 |
| abrupt mild | 77 | 126 | 79 | 102 | 55 | 105 | 78 | **84** | 59 |
| abrupt severe | 1545 | 459 | 1043 | 269 | 187 | 436 | 1079 | **195** | 155 |
| gradual mild | 57 | 108 | 59 | 105 | 78 | 78 | 56 | **63** | 166 |
| gradual severe | 1325 | 243 | 407 | 299 | 328 | 228 | 409 | **361** | 867 |
| recurring | 2805 | 1217 | 2595 | 1449 | 547 | 1234 | 2381 | **385** | 435 |
| high noise | 1606 | 785 | 1097 | 702 | 383 | 690 | 1125 | **580** | 253 |
| sparse feedback | 2928 | 1994 | 2928 | 1211 | 2937 | 2045 | 2928 | **1133** | 956 |
| delayed feedback | 1973 | 723 | 1301 | 513 | 355 | 662 | 1360 | **375** | 299 |

Behaviour, E against *C recalibrated* (linear | nonlinear):

| | E | C recalibrated |
|---|---|---|
| False revisions per run, stationary | 0.00 \| 0.05 | 0.05 \| 0.05 |
| False revisions per run, noise burst | 0.00 \| 0.05 | 1.10 \| 1.05 |
| Trials to detect a severe change | 9 \| 9.5 | 19 \| 19 |
| Trials to replace the model after it | 41 \| 45 | 19 \| 19 |
| Regret in the first 100 trials of regimes 2, 3, 4 (recurring) | 484, 335, 448 \| 169, 53, 67 | 682, 638, 674 \| 180, 181, 170 |

Plain challengers (D 200) made about 20 false revisions per run.

## Statistical analysis

Differences are paired by seed: percentile-bootstrap 95% intervals, and
sign-flip permutation p-values (50,000 resamples) Holm-adjusted over all
140 comparisons. The oracle is a reference and not part of that family.

| E against | better | worse | inconclusive |
|---|---|---|---|
| A never adapts | 12 | 4 | 4 |
| B 200 | 17 | 0 | 3 |
| B 800 | 13 | 4 | 3 |
| C experiment 19's reset | 7 | 0 | 13 |
| **C recalibrated** | **6** | **2** | **12** |
| D 200 | 12 | 0 | 8 |
| D 800 | 13 | 3 | 4 |

- E loses to A under the noise burst (both environments) and under both
  mild changes in the linear one: the expected null, and worse than null.
- E beats *C recalibrated* under noise bursts and sparse feedback in both
  environments, and under severe and delayed change in the linear one.
  It loses under nonlinear abrupt mild change (+29, p = .032) and
  nonlinear high noise (+197, p = .003). The sparse-feedback win is
  partly an artefact: a detector calibrated on 200 outcomes has hardly
  started when only a quarter of outcomes arrive.
- On recurring regimes E's mean is lower than *C recalibrated*'s (-665
  linear, -162 nonlinear) but neither survives correction (p = .12, 1.0).

### Verdicts

- **H1: partly supported.** True against experiment 19's reset (7 wins,
  no losses). Against a properly calibrated reset the result depends on
  the setting.
- **H2: supported**, and it is the governor's most consistent advantage.
- **H3: supported by ablation** (below). Against the calibrated reset the
  difference is in the right direction but inconclusive.
- **H4: not supported.** Gains over the calibrated reset are concentrated
  in the linear environment; both losses are in the nonlinear one.

### Ablation

Each variant removes one part. Differences are E minus the variant, so
negative means the part helps. Holm-adjusted over all 60 comparisons.

| Part removed | Effect of having it |
|---|---|
| Recall of retired models | **Helps when regimes recur**: -493 (p = .021) linear, -280 (p = .001) nonlinear. No measurable effect elsewhere |
| Suspension | **Mixed**: helps under severe change (-359, -231, p = .001), hurts in noise bursts (+194, +60, p = .002). It accounts for the whole burst loss |
| Likelihood evidence test | **No measurable effect on regret.** It does cut false revisions (burst 0.70 to 0.00 linear, 0.60 to 0.05 nonlinear; stationary 0.25 to 0.00, 0.50 to 0.05) |
| Calibration alarm (RQ2) | **Inconclusive.** Large mean gains under gradual and recurring change (-1493, -1318 linear) but none survive correction |
| CUSUM alarm | No measurable benefit once the calibration alarm is present |

So the most elaborate mechanism, the sequential test, buys stability
rather than reward. In this task a wrong switch is cheap, because the
replacement relearns the same regime quickly.

### Follow-up: a wrong functional form

A linear model in a stationary nonlinear world, 20 seeds:

| | regret |
|---|---|
| Linear, never adapts | 1068 |
| Governor allowed only linear models | 1080 |
| Governor allowed linear and quadratic models | **55** [48, 62] |
| Correct form from the start | 5.8 |

It adopted the quadratic form in 20 of 20 runs (mean trial 125), each
time under the diagnosis *misspecification*. When the truth was linear it
wrongly adopted the quadratic form in 1 of 20.

### Follow-up: experiment 19's missed detections

Experiment 19 left open why CUSUM missed 6 of 15 severe shifts with a
nonlinear model. Replaying its own agents and seeds and changing only
what is monitored:

- **First hypothesis, refuted.** Signed residuals of opposite-sign
  actions cancel, so the monitored mean barely moves. If that were the
  cause, monitoring |residual| would fix it. It did not: 7 of 15 missed.
- **Second hypothesis, supported.** CUSUM set its threshold from the
  first 30 residuals, produced by the first barely determined fits.
  Their spread was 4.66 where the true noise is 0.30, so the threshold
  was about 15 times too high.

| nonlinear, sign flip | detected | missed | false alarm first | latency |
|---|---|---|---|---|
| Experiment 19's setting | 9/15 | 6 | 0 | 125 |
| Calibrated on 30 settled residuals | 6/15 | 0 | 9 | 3.8 |
| Calibrated on 200 settled residuals | **14/15** | 0 | 1 | **3.2** |

The second hypothesis was formed after seeing the first fail, on the same
seeds, so it is well supported but not independently confirmed.
Experiment 19's own results stand as recorded; this explains them.

## Limitations

- One scalar state, one family of environments, one change magnitude per
  label, and no more than three changes per run.
- The effect of all actions changes together. Changes to a single action,
  which would leave less evidence, were not tested.
- Every condition is told the correct functional form in the main run.
- The bound on wrong promotions assumes the incumbent's parameters are
  known and its noise estimate right. Neither holds exactly, so the
  measured false-revision rates matter more than the bound.
- With 140 corrected comparisons and 20 seeds, "inconclusive" often means
  a moderate difference that could not be resolved, not equality.

**Disclosure.** Everything was tuned on calibration seeds. After a first
look at evaluation seeds three things changed, none of them the
governor's decisions, which were frozen: the permutation count rose from
2,000 to 50,000 (with 2,000 no comparison could pass the correction), the
oracle left the test family, and the stronger *C recalibrated* baseline
was added. A later change to how abrupt and gradual changes are
*labelled* was checked to leave every decision identical.

## Interpretation

Competing models make adaptation *safer* more than they make it *faster*.
The governor notices a change sooner than the calibrated reset but takes
about twice as long to act, because it demands evidence. Where a wrong
revision is costly, or an old regime may return, that is a good trade.
Where changes are mild it is not, and never adapting is better still.
A well-calibrated detector with a plain reset is a much stronger baseline
than experiment 19 suggested, and a simpler one.

## Future experiments

- Suspension that first asks whether noise, rather than the model, has
  changed. It is the one part shown to do clear harm.
- Changes confined to one action, and environments where a wrong switch
  is expensive, which is where the evidence test ought to pay.
- An independent replication of the CUSUM calibration finding.

---

**Later addendum (nothing above was changed).**
[Experiment 24](../exp24_noise_aware_suspension/RESULTS.md) fixed the
suspension rule that caused the noise-burst losses, and it is now the
default. The scripts here pin the old rule, so these numbers still
reproduce. On its fresh seeds the governor's false revisions were 0.15 to
0.20 per run, higher than the 0 to 0.05 above.
