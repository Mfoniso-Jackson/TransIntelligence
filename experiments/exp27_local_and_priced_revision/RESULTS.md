# Experiment 27 results: local and priced revision

Ran: `PYTHONPATH=. python experiments/exp27_local_and_priced_revision/run.py`
(4 min on 4 cores). Complete output: `output/main.txt`;
settings: `output/calibration.txt`.

**In short.** Keeping the data of actions that did not change lowers mean
regret by 25 to 77% when only one action changes, significantly in 4 of 6
settings, and is never significantly worse than relearning everything. A
governor told the price of a revision spends less when the price is high.
Two old weaknesses remain: never adapting still wins under mild linear
change, and the calibrated reset still wins under high nonlinear noise.

## Hypothesis

Fixed, with margin, prices and seeds, in a commit made before evaluation:

- **H1.** When one action changes, local revision has lower regret than whole.
- **H2.** So it has under mild change.
- **H3.** When every action changes substantially it is not materially
  worse: the upper end of the 95% interval is below 10% of whole
  revision's regret.
- **H4.** At prices of 100 and 500, a local governor that knows the price
  has lower cost over all scenarios than one that does not.

## Background

Until now a new model learned only from data since the change, so the
governor discarded what it knew of unchanged actions. Experiment 26 named
this, and revisions made without regard to their price, as the next things
to fix.

## Methodology

Experiment 21's environment and decision rule, with 1600 trials.

- *Local* (`still_valid`): at every fit, each action's older data is
  pooled with the newer unless the two differ at level 0.01 (a Chow test).
- *Priced* (`RevisionValue`): besides passing the evidence test, a
  challenger must be expected to repay its price over the remaining
  trials. The gain if it is right and the harm if it is wrong are weighted
  by the evidence.

`local_alpha` was chosen on seeds 1000-1007, where the pricing rule was
also developed. Evaluation uses seeds 400-429.

## Baselines

Whole revision (experiment 24's governor), the same with pricing, never
adapting, and the calibrated CUSUM reset.

## Variables

Independent: condition, scenario (12), environment, price. Controlled:
states, noise, feedback and decision rule per seed.

## Metrics

Cumulative regret; regret plus price times revisions; experiment 21's
secondary metrics. "Revision" means replacing the serving model. The
"strict" count also charges refits that overturn old knowledge about an
action, which both governors do.

## Results

Mean regret, revisions free (linear \| nonlinear):

| | local | whole | never adapts | calibrated reset |
|---|---|---|---|---|
| stationary | 1 \| 8 | 1 \| 9 | 1 \| 7 | 55 \| 20 |
| noise burst | 23 \| 11 | 23 \| 12 | 1 \| 8 | 500 \| 208 |
| abrupt mild | 107 \| 82 | 227 \| 79 | **30** \| 81 | 187 \| **65** |
| gradual mild | 115 \| 63 | 349 \| 66 | **28** \| **60** | 320 \| 76 |
| abrupt severe | **460** \| 206 | 484 \| 220 | 9616 \| 1503 | 726 \| **199** |
| gradual severe | **710** \| **291** | 1132 \| 348 | 9917 \| 1300 | 1575 \| 363 |
| recurring | **1062** \| 417 | 1326 \| **400** | 13922 \| 2775 | 2292 \| 538 |
| high noise | 1011 \| 574 | 1115 \| 546 | 8949 \| 1654 | **883** \| **417** |
| sparse feedback | **2995** \| 1168 | 2998 \| **1127** | 12543 \| 3079 | 12543 \| 3094 |
| one large | **260** \| **147** | 390 \| 197 | 2066 \| 369 | 477 \| 160 |
| one small | **38** \| **41** | 164 \| 94 | 125 \| 232 | 441 \| 157 |
| one recurring | **650** \| **163** | 939 \| 215 | 1823 \| 322 | 1352 \| 441 |

Cost with revisions priced, mean over all scenarios:

| | local, told the price | local | whole, told the price | whole | never adapts | reset |
|---|---|---|---|---|---|---|
| 100, linear | **786** | 807 | 948 | 941 | 4918 | 1913 |
| 100, nonlinear | **377** | 416 | 390 | 415 | 949 | 607 |
| 500, linear | **1303** | 1560 | 1600 | 1655 | 4918 | 2447 |
| 500, nonlinear | 725 | 1023 | **720** | 972 | 949 | 1121 |

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted over 72 comparisons
of regret and, separately, 40 of priced cost.

- **H1: partly supported.** Lower in all six settings. Significant in
  linear `one_small` (p = .001) and in all three nonlinear ones (p = .001,
  .001, .009). Linear `one_large` (p = .20) and `one_recurring` (p = 1.0)
  are inconclusive.
- **H2: supported in 1 of 4 settings,** linear gradual change (-234,
  p = .001). Linear abrupt change is inconclusive (-120, p = .13). In the
  nonlinear environment there is no sign of a benefit.
- **H3: shown in 8 of 10 settings.** Not shown for nonlinear recurring
  change (+4.2%, limit 30.7%) or nonlinear high noise (+5.2%, limit
  13.3%). Neither difference is significant.
- **H4: supported in 3 of 4 cases.** At 500: -257 and -297; at 100,
  nonlinear: -39 (all p = .001). At 100, linear, inconclusive (-22,
  p = 1.0). Under the strict count all four are significant.
- Against the calibrated reset, the local governor is better in 13
  settings, worse in 1 (nonlinear high noise, +158, p = .001) and
  inconclusive in 10.
- Against never adapting it is worse in both linear mild settings (+77,
  +87, p = .002, .001).

## Limitations

- In the nonlinear environment, being told the price does the work:
  adding local revision to it changes nothing measurable.
- Under the strict count at 500, never adapting beats the priced governor
  in the nonlinear environment (949 against 1221, p = .001). Overturning
  refits are not themselves weighed against the price.
- `RevisionValue` is told how many trials remain and trusts both models'
  means, so it overrates challengers fitted to little data.
- The test cannot confirm that an action is unchanged. It only fails to
  find a difference.
- One family of environments, and the same six actions throughout.

## Interpretation

What a change did not touch is worth keeping. Asking the question per
action, and asking it again at each refit, gives that without a cost
detectable elsewhere. It does not address the remaining failures. Under
mild linear change the loss comes from adapting at all, and under high
noise from adapting late.

During development, recalled models at first reabsorbed data they had only
set aside, which more than doubled regret in linear `one_recurring`. This was
found and fixed on the calibration seeds, and has a test.

**The evaluation was run twice.** After the first run, a check that older
experiments still reproduce found that recalled models kept slightly
different data than before, so the "whole" arm was not exactly the old
governor. That was corrected and everything re-run on the same seeds.
Means moved by at most 12 and no verdict changed. The numbers here are
from the second run.

## Future experiments

- Weigh overturning refits against the price too.
- Say how much a model's own detection delay and false-alarm rate matter:
  the entry question for Phase 9.

---

**Later addendum (nothing above was changed).**
[Experiment 28](../exp28_self_model/RESULTS.md) found that the loss under
high noise comes mostly from answers left unchecked after the switch, not
from adapting late as suggested above.
