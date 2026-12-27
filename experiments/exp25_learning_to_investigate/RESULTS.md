# Experiment 25 results: learning to investigate

Ran: `PYTHONPATH=. python experiments/exp25_learning_to_investigate/run.py`
(10 min on 4 cores). Complete output: `output/main.txt`.

**In short.** The new policy (`LearningInvestigator`) pays 50 to 68% less
to watch a world that does not change, and handles a change to a single
action, where the old value-of-information policy (`voi`) failed. The
reason is not the one that motivated it: learning how often and how much
the world changes made no measurable difference. Keeping one joint belief
about *which* actions changed did.

## Hypothesis

Fixed, with margin, grids and seeds, in a commit made before evaluation:

- **H1.** With no change or a mild one, `learn` has lower total loss than `voi`.
- **H2.** After larger changes it is not materially worse than `voi`: the
  upper end of the 95% interval is below 10% of `voi`'s loss.
- **H3.** Averaged over all scenarios it beats every other policy.

## Background

Experiment 22 found that `voi` overpaid when little changed. The suspected
cause was that it assumed the rate and size of change.

## Methodology

Experiment 22's setting: after 120 observed trials, outcomes are seen only
by buying probes at 0.5 each, and total loss is regret plus their price.
`learn` keeps a Bayesian filter over three explanations (nothing changed,
everything did, or one action did). It updates the rate, the size, and how
often changes are shared, at each model revision.

## Baselines

Never, random, periodic, uncertainty-triggered and `voi`, each re-tuned
over all five scenarios on seeds 1000-1007 with five settings, as `learn`
was. Evaluation uses seeds 200-219.

## Variables

Independent: policy, environment, scenario. New scenario `single_action`:
only `large_down` changes, by a sign flip. Controlled: price, governor
(experiment 22's), world and noise per seed.

## Metrics

Total loss (primary), regret, probes, share of runs that revised after the
change, trials until they did.

## Results

Mean total loss; best in bold.

| linear | never | random | periodic | uncertainty | voi | learn |
|---|---|---|---|---|---|---|
| stationary | **2** | 593 | 149 | 429 | 119 | 38 |
| abrupt mild | **77** | 605 | 189 | 453 | 203 | 145 |
| abrupt severe | 18850 | 1157 | 1793 | 1267 | **1051** | 1247 |
| recurring | 15054 | 2219 | 3711 | 2019 | 3374 | **1915** |
| single action | 7877 | **1185** | 1458 | 1819 | 5083 | 1493 |
| mean | 8372 | 1152 | 1460 | 1197 | 1966 | **968** |

| nonlinear | never | random | periodic | uncertainty | voi | learn |
|---|---|---|---|---|---|---|
| stationary | **17** | 301 | 374 | 210 | 174 | 87 |
| abrupt mild | **133** | 334 | 400 | 196 | 367 | 246 |
| abrupt severe | 3340 | 668 | 637 | 976 | 643 | **561** |
| recurring | 2678 | 1374 | 1414 | 1119 | 1051 | **882** |
| single action | 804 | 542 | 594 | 606 | 1293 | **511** |
| mean | 1395 | 644 | 684 | 621 | 706 | **457** |

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted over 60 comparisons
(ablation: 48).

- **H1: partly supported.** Shown when nothing changes (-81, -87, both
  p = .001). Under mild change the direction is right but does not
  survive correction (-58, p = 1.0; -121, p = .19).
- **H2: shown in 3 of 6 settings.** Not shown for abrupt severe change in
  either environment (+18.7%, limit 37.8%; -12.8%, limit 11.2%) or
  nonlinear recurring change (-16.1%, limit 12.9%). No setting is
  significantly worse than `voi`.
- **H3: partly supported.** Its mean is the lowest in both environments.
  That is significant against `voi`, periodic and never in both, against
  random only in the nonlinear one, and against the uncertainty policy in
  neither (p = .10, .07).

### Ablation

Mean over scenarios, `learn` minus the variant (linear, nonlinear):

| Variant | Difference | |
|---|---|---|
| Rate not learned | -16, +11 | no measurable effect |
| Size not learned | -23, +36 | no measurable effect |
| Every change treated as single | **-781, -132** (p = .003, .001) | sharing helps when all actions change |
| Every change treated as shared | **-861, -129** (p = .001, .04) | separating helps when one does |

All four variants are as cheap as `learn` when nothing changes. So that
saving comes from something they all have and `voi` lacks. The candidates
are one budget of doubt for the whole world instead of one per action, and
being able to withdraw a false alarm from every action. This experiment
does not separate them.

## Limitations

- Three changes per run at most give little to learn a rate or size from.
  Those parts may matter over longer lives. Here they are not justified.
- Changes are either shared by all or confined to one action. Nothing in
  between was tested, and only one action was tried as the single one.
- `learn` was developed on the calibration seeds, scenarios included.
- It learns from the governor's revisions, mistaken ones included.
- One price. Settings are tuned per environment.

## Interpretation

The old policy's fault was structural: it treated each action as its own
independent worry. Representing how worries are related did more than
estimating their size. That echoes experiment 23, where a better
representation mattered more than better monitoring.

Never looking is still best when nothing changes. The remaining loss of
38 and 87 is the price of not knowing that in advance.

## Future experiments

- Isolate which shared part saves the money when nothing changes.
- Long runs with many changes, where rates can actually be learned.
- Changes that affect some but not all actions.
