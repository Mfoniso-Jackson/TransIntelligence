# Experiment 23 results: integrated agency

Ran: `PYTHONPATH=. python experiments/exp23_integrated_agency/run.py`
(15 s). Complete output: `output/main.txt`.

**In short.** The assembled agent works, and its two main capabilities
need each other. Neither inferring hidden structure nor governing models
gave a detectable benefit alone. Together they cut regret by more than half.

## Hypothesis

Fixed before running on the evaluation seeds:

- **H1.** Each capability alone lowers regret.
- **H2.** They interact: knowing the structure removes unexplained
  variance from the residuals, so governance gains more with it.

## Background

Experiments 16 and 19 showed that parts validated separately can interact
badly. This tests the whole Phase 7 and 8 architecture at once.

## Methodology

`IntegratedWorld`, 1600 steps, one persistent run per seed. The agent
controls a tank. One of three other entities secretly drives it; the
driver changes at step 1000, and the effect of the agent's actions
reverses every 400 steps. Readings are noisy and 15% of the entities'
are missing. The agent (`AdaptiveAgent`) must infer the driver by partial
correlation, hold that as a revisable belief, learn its actions' effects,
notice when they reverse, and recover old models when a regime returns.

## Baselines

A 2x2 design: structure (inferred or not) by governance (the Phase 8
governor or the plain learner). `told_structure` is governance with the
true driver supplied, as a reference for what better inference could add.

## Variables

Independent: the two capabilities. Controlled: world, noise and missing
readings per seed. Seeds 0-19.

## Metrics

Cumulative regret, overall and per regime; prediction RMSE; how often the
believed driver was the true one; switches and rollbacks.

## Results

| | regret [95% CI] | regime 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| neither | 14522 [13228, 16047] | 654 | 7399 | 780 | 5690 |
| structure only | 15505 [14334, 17020] | 537 | 8336 | 1237 | 5394 |
| governance only | 11496 [9211, 14046] | 645 | 5293 | 2240 | 3318 |
| **both** | **6437** [5623, 7247] | 538 | 2963 | 1194 | 1743 |
| told structure | 4439 [3665, 5285] | 441 | 2007 | 891 | 1100 |

With both, the believed driver was right 83% of the time before the
driver changed and 54% after. A run made 3.25 switches and 2.6 rollbacks
on average, against 3 true changes of the actions' effects.

## Statistical analysis

Paired by seed; bootstrap intervals; permutation p-values, Holm-adjusted.

| effect on regret | difference | 95% CI | p |
|---|---|---|---|
| structure alone | +982 | [-468, 2643] | .26 |
| governance alone | -3027 | [-6169, 183] | .17 |
| structure, given governance | -5059 | [-7320, -3066] | .0002 |
| governance, given structure | -9068 | [-10769, -7716] | .0001 |
| **interaction** | **-6041** | [-8998, -3049] | .004 |
| inferring instead of being told | +1998 | [973, 3007] | .006 |

- **H1: not supported**, for either capability.
- **H2: supported.** The interaction is what the design was built to find.

## Limitations

- Inference is slow to follow a new driver: 150 steps per window, and two
  windows pooled. That is where most of the remaining gap probably lies,
  though the runs do not isolate it.
- The interaction's explanation (less unexplained variance) motivated the
  hypothesis but was not itself measured.
- The kind of structure sought (one linear driver among three known
  candidates) is given. Only which one is inferred.
- Total revisions exceed true changes, so some were unnecessary or came
  in more than one step.
- Investigation is not part of this design.

**Disclosure.** The world first limited the tank's level by clipping it.
That made its dynamics unlearnable for every condition, so clipping was
replaced by a leak before any evaluation seed was run.

## Interpretation

Governance judges a model by its errors. If those errors are inflated by
something the agent does not represent, real changes are hard to see and
false ones easy to imagine. A better representation is therefore worth
more to an agent that monitors itself. A test of either part alone would
have wrongly suggested that neither is worth building.

## Future experiments

- Separate the noise explanation from others by adding matched noise.
- Let the governor treat the structural belief as a model to be
  challenged, instead of fixed windows.
- Add priced investigation to the integrated agent.
