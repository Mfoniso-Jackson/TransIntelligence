# Experiment 22 results: active model investigation

Ran: `PYTHONPATH=. python experiments/exp22_active_model_investigation/run.py`
(about 10 min on 4 cores). Complete output: `output/main.txt`.

**In short.** When looking costs something, weighing its value (VOI) was
never significantly worse than probing at random, on a schedule or when
uncertain. It was better in 8 of 24 comparisons and inconclusive in 16.
But when nothing changes, or only mildly, the best policy was not to look
at all, and VOI did not work that out: it overpaid.

## Hypothesis

Fixed before running on the evaluation seeds:

- **H1.** VOI gives lower total loss than random, periodic and
  uncertainty-triggered investigation.
- **H2.** VOI needs less retuning: settings chosen in linear environments
  at one price carry over to nonlinear ones and to another price better
  than the other policies' settings do.
- **H3.** No policy beats never looking when nothing changes.

## Background

Value of information (Howard 1966): information is worth what it is
expected to improve in later decisions. See `docs/related-work.md`
section 7a.

## Methodology

`ScheduledRegimeEnv`, 1600 trials. For 120 trials outcomes are observed.
After that the agent still pays for bad actions but sees no outcome
unless it buys a probe: the result of one action of its choice in the
current state. All policies feed an identical model governor, so only the
choice of probes differs. Total loss is regret plus price times probes.

## Baselines

Never probing; random; periodic (cycling through the actions);
uncertainty-triggered (the least certain action, past a threshold). The
last shares VOI's belief about change exactly, so those two differ only
in whether uncertainty is weighed by its effect on decisions.

## Variables

Independent: policy, scenario (stationary, abrupt mild, abrupt severe,
recurring), environment, probe price (0.5 or 2.0). Each policy has five
settings, tuned by total loss on seeds 1000-1007; results use seeds 0-19.

## Metrics

Total loss (primary), regret (decision quality), probes, information
gained (nats, scored alike for all), prediction RMSE, whether and how
soon the change led to a model revision, regret saved per probe (sample
efficiency).

## Results

Mean total loss at price 0.5; best in bold.

| | never | random | periodic | uncertainty | VOI |
|---|---|---|---|---|---|
| linear, stationary | **2** | 592 | 149 | 555 | 245 |
| linear, abrupt mild | **74** | 629 | 183 | 610 | 257 |
| linear, abrupt severe | 19047 | 1330 | 3573 | 1280 | **1059** |
| linear, recurring | 15193 | 2057 | 6043 | **1762** | 2378 |
| nonlinear, stationary | **15** | 303 | 374 | 487 | 201 |
| nonlinear, abrupt mild | **136** | 336 | 406 | 455 | 400 |
| nonlinear, abrupt severe | 3311 | 664 | 837 | 675 | **548** |
| nonlinear, recurring | 2652 | 1266 | 955 | **813** | 1119 |

After a severe change:

| | probes bought | trials to a revision | regret saved per probe |
|---|---|---|---|
| random | 1183 \| 596 | 40 \| 84 | 15.5 \| 4.9 |
| periodic | 296 \| 740 | 136 \| 74 | 52.8 \| 3.8 |
| uncertainty | 1154 \| 854 | 18 \| 27 | 15.9 \| 3.6 |
| VOI | 430 \| 464 | 32 \| 34 | 42.4 \| 6.5 |

(linear \| nonlinear). The uncertainty policy gains the most information
of the belief-based pair in every setting, usually without a matching
gain in decisions.

## Statistical analysis

Paired by seed; bootstrap intervals; sign-flip permutation p-values
(50,000), Holm-adjusted over all 32 lines.

| VOI against | better | worse | inconclusive |
|---|---|---|---|
| random | 2 | 0 | 6 |
| periodic | 3 | 0 | 5 |
| uncertainty | 3 | 0 | 5 |
| never | 4 | **4** | 0 |

Loss added by keeping settings tuned at (linear, 0.5) instead of
retuning. These intervals are not corrected for multiplicity:

| | to nonlinear | to price 2.0 |
|---|---|---|
| random | 97 [7, 178] | 307 [-110, 707] |
| periodic | -27 [-215, 183] | 0 (same setting) |
| uncertainty | 147 [101, 192] | 705 [427, 968] |
| VOI | 108 [-35, 275] | 82 [-293, 554] |

### Verdicts

- **H1: partly supported.** The gains come mostly from spending less when
  there is little to find. On recurring regimes the uncorrected intervals
  favour the uncertainty policy (+617 [132, 1130], +306 [71, 571]).
- **H2: not supported as stated.** VOI's setting moved better to a new
  price than the uncertainty threshold did, but the periodic schedule
  moved at least as well, and VOI's own intervals are wide.
- **H3: supported.** Never looking was best in both stationary settings,
  and also under mild change, where acting on the old model costs little.

## Limitations

- VOI is told the probe price. The others are not, but are tuned at it.
- Both belief-based policies assume a rate and size of change that match
  none of the scenarios exactly. An assumed size of 1.0 is a likely
  reason VOI overpays under mild and no change. That was not tested.
- VOI is myopic: one batch of probes of one action at a time, with
  actions treated as independent.
- In the nonlinear environment VOI's best setting was the lowest offered
  (1/4000), so it may be slightly under-tuned there.
- It is much the most expensive policy to compute, about five times the
  run time of the others here.
- "Transfer" means settings moved across environments and prices in one
  synthetic family. It is not cross-domain transfer.

**Disclosure.** The first version of VOI did hardly better than never
looking, on calibration seeds (`output/calibration_before_fix.txt`). The
cause was a bug, not the principle: doubt about an action was never
cleared after the governor adopted a new model, so VOI kept probing two
actions for ever. It was also limited to one probe every five steps while
others could probe at each one. Both were fixed, for the uncertainty
policy too where it shared the bug, and the settings grids were widened,
before any evaluation result was seen.

## Interpretation

Asking what an answer is *worth* rather than how *uncertain* one is saves
money where the answer matters little. It does not help, and may hurt,
when the world changes often and speed of re-learning dominates. No
policy recognised that a mildly changing world is not worth watching,
which is the clearest target for improvement. For Phase 9 and 10 this is
a caution: a policy is only as good as its beliefs about how the world
changes.

## Future experiments

- Learn the rate and size of change from experience instead of assuming them.
- Value a sequence of probes jointly, across actions that change together.
- Settings where only one action changes, which should favour choosing
  *what* to probe over probing everything.

---

**Later addendum (nothing above was changed).**
[Experiment 25](../exp25_learning_to_investigate/RESULTS.md) built a
policy that pays far less when nothing changes. It also tested the
suggestion above that a wrongly assumed size of change was to blame, and
found no support for it.
