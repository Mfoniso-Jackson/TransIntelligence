# Experiment 30 results: detecting and revising each action separately

Ran: `PYTHONPATH=. python experiments/exp30_per_action_governor/run.py`
(14 min on 4 cores). Settings: `calibration.py`. Complete output:
`output/main.txt`.

**In short.** Giving each action its own model, evidence and revisions cut
regret by 49% (linear) and 35% (nonlinear) in the earlier scenarios, and by
73% and 64% when changes are frequent. That matches a learner told what
changed. Part of the gain comes from assuming that change moves an effect
by a constant. In linear worlds where it does not, that assumption costs
50% more regret than doing without it.

## Hypothesis

Fixed, with settings and seeds, in a commit made before evaluation.

- **H1.** Lower mean regret than the present governor in the scenarios of
  experiments 21-27, in both environments.
- **H2.** In long-lived worlds, at least half of the gap between the
  present governor and `told_changes` is closed, in both.
- **H3.** Lower mean regret than the present governor in tilted worlds.
- **H4.** `no_shift` has lower mean regret than the present governor in
  long-lived worlds.
- **H5.** No material loss (upper limit under 10%) in the three standing
  failures.

## Background

Experiment 29 traced the governor's losses under frequent change to its
one-challenge-at-a-time procedure for one model of all actions.

## Methodology

After each outcome, `PerActionGovernor` compares three explanations of
that action's latest outcomes: nothing changed, allowing for outliers; the
effect moved by a constant; or it changed in another way. It revises when
one of the last two is more likely than the first by a factor of e^10.
After a constant move it keeps the old data, shifted, for as long as new
outcomes do not contradict them.

All earlier environments change by constant moves, so that correction could
simply have been built to fit them. Two checks address this. `no_shift`
removes the correction. *Tilted* worlds, new here, change how an action's
outcome depends on the state, which no constant corrects.

The method was developed on seeds 1000-1005 and its two settings compared
on 1000-1007. The calibration criterion favoured an evidence threshold of
6 by 4%; 10 was used because 6 gave 18 to 42 false revisions per noise
burst. Evaluation: seeds 700-729 (12 scenarios, 1600 trials) and 700-715
(4 patterns, 8000 trials, about 40 changes).

## Baselines

The present governor, never adapting, the calibrated reset, `no_shift`,
and `told_changes` from experiment 29.

## Variables

Independent: method, scenario or pattern, kind of change, environment.
Controlled: states, noise and changes per seed.

## Metrics

Cumulative regret; false revisions; revisions; adaptation latency; rows
fitted (computation).

## Results

Mean regret over the 12 scenarios:

| | per action | present governor | no shift | calibrated reset | never adapts |
|---|---|---|---|---|---|
| linear | **331** | 645 | 441 | 1851 | 4885 |
| nonlinear | **179** | 274 | 278 | 479 | 956 |

Mean regret in long-lived worlds:

| change | environment | per action | present governor | no shift | *told changes* |
|---|---|---|---|---|---|
| moves | linear | **3146** | 11539 | 4717 | 3348 |
| moves | nonlinear | **1359** | 3816 | 3164 | 1577 |
| tilts | linear | 4567 | 4921 | **3054** | 4555 |
| tilts | nonlinear | 1870 | 2929 | **1707** | 2085 |

After an abrupt severe change it adapted in 5 trials instead of 35
(linear) and 8 instead of 43 (nonlinear), fitting about twice as many rows.

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted within each family.

- **H1: supported.** -314 [-363, -268] and -95 [-111, -80], both
  p = .0002. By scenario: better in 18 of 24, worse in none, inconclusive
  in 6. Against the calibrated reset: 22, 0 and 2.
- **H2: supported.** 102% and 110% of the gap closed. (`told_changes` is
  not a floor: it relearns a changed action from nothing.)
- **H3: nonlinear only.** -1058 [-1261, -842], p = .003. Linear: -355
  [-898, 271], p = 1.0.
- **H4: linear only.** -6822 [-7562, -5948], p = .003. Nonlinear: -653
  [-1075, -119], p = .37 after correction.
- **H5: shown in two of three.** Gradual mild linear change: 15 against
  29 for never adapting. High nonlinear noise: 328 against 393 for the
  reset. Abrupt mild linear change: 29 against 30, but the upper limit is
  12%, just outside the margin.
- **The shift assumption.** With it, regret is lower where changes are
  moves (-33% and -57%, both p = .003), and higher in tilted linear worlds
  (+50%, p = .003). In tilted nonlinear worlds the difference is
  inconclusive (+10%, p = 1.0).

**Cost.** In a burst of noise it made about 1.2 false revisions, against
about 0.1. Regret was 27 against 10 (linear) and 20 against 19
(nonlinear), neither difference significant. In the linear burst it was
significantly worse than never adapting (27 against 1).

## Limitations

- The method was designed knowing how these worlds change. The evaluation
  seeds are new, but the environments are not, apart from the tilted ones.
- It is given the right functional form. The present governor can compare
  forms; this one cannot.
- It does not recall retired models, price revisions, suspend itself or
  use the model registry. Its audit trail keeps each replaced model.
- It assumes that actions share one noise level and nothing else. With
  many actions, or few trials each, separate models would learn slowly.
- `no_shift` and `per_action` were not combined or chosen between
  automatically.

## Interpretation

The bottleneck experiment 29 pointed to was real, and removing it matters
more than any refinement of the old procedure so far. Separate revision
helps by itself in the linear environment. Keeping shifted old data is a
bet on how the world changes: large gains when right, a real cost when
wrong. An agent that must live in unknown worlds should learn which bet to
make.

## Future experiments

- Learn from its own revisions whether changes tend to be constant moves,
  and keep shifted data only if so.
- Repeat experiment 29's self-model test on this governor.
- A different domain (Phase 10).
