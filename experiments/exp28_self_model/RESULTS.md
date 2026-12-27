# Experiment 28 results: a first, narrow self-model

Ran: `PYTHONPATH=. python experiments/exp28_self_model/run.py`
(9.5 min on 4 cores). Complete output: `output/main.txt`; settings:
`output/calibration.txt`.

**In short.** By the rule fixed in advance, the self-model does not earn
its place. Knowing which of its answers were unchecked since a change
helped the governor in the nonlinear environment (mean regret -8%,
p = .001), and more than a fixed schedule did. It did not significantly
reduce any of the three failures it was meant to fix, showed no benefit
over the schedule in the linear environment, and made one linear setting
worse. The idea first proposed for this phase, knowing one's own detection
delay and false-alarm rate, could not have fixed those failures by
choosing thresholds.

## Hypothesis

Fixed, with margin, settings, seeds and decision rule, in a commit made
before evaluation:

- **H1.** Even the evidence threshold or waiting time that is best in
  hindsight leaves the governor worse than never adapting in both mild
  linear scenarios, and than the calibrated reset in high nonlinear noise.
- **H2.** The self-model lowers the governor's regret in those three.
- **H3.** Elsewhere it is within 10% of the governor without it.
- **H4.** Averaged over all scenarios it beats a fixed schedule of retries,
  and itself without knowledge of where its answers come from.

The self-model earns its place only if H2 and H4 hold.

## Background

Experiment 27 left three failures. They were described as adapting too
readily and too late, which suggested an agent that models its own
detection delay and false-alarm rate. Runs on the calibration seeds
contradicted that. The governor's excess regret under high noise lasted
for hundreds of trials after it had switched. It was acting greedily on
answers it had not checked since the change. The reset checks them all,
because it is forced to explore.

## Methodology

Experiment 21's environment, 12 scenarios, 1600 trials. After a revision,
the self-model records for each action whether its answer predates the
change and how often it was checked since, and derives the probability
that it is out of date. It retries an action when the expected gain over
the remaining trials exceeds what the retry gives up.

The self-model was developed on seeds 1000-1007. Three faults were found
and fixed there: it ignored outcomes not yet refitted on, ignored that
retries are cheaper in some states, and assumed that a checked answer
could still be wrong by the full amount. Settings (3 retries; shift 2.0)
were chosen on the same seeds. Evaluation uses seeds 500-529.

## Baselines

The governor alone; three retries of every action after each revision
(`recheck_3`); the self-model without provenance (`stated_only`, which
trusts each prediction's stated uncertainty); never adapting; the
calibrated reset. For H1, seven other settings of the governor.

## Variables

Independent: policy, scenario, environment. Controlled: states, noise and
feedback per seed. The self-model and `stated_only` are told how many
trials remain; the others are not.

## Metrics

Cumulative regret; exploratory trials; experiment 21's secondary metrics.

## Results

Mean regret (linear \| nonlinear):

| | self-model | governor | recheck_3 | stated_only | never adapts | reset |
|---|---|---|---|---|---|---|
| stationary | 1 \| 4 | 1 \| 4 | 1 \| 4 | 1 \| 4 | 1 \| 3 | 146 \| 28 |
| noise burst | 20 \| 10 | 19 \| 10 | 19 \| 10 | 19 \| 10 | 1 \| 4 | 432 \| 212 |
| abrupt mild | 64 \| 41 | 81 \| 80 | 56 \| 66 | 79 \| 71 | 31 \| 74 | 201 \| 73 |
| gradual mild | 94 \| 52 | 94 \| 60 | 113 \| 56 | 104 \| 54 | 29 \| 54 | 342 \| 91 |
| abrupt severe | 609 \| 202 | 584 \| 199 | 545 \| 191 | 541 \| 226 | 10039 \| 1619 | 827 \| 218 |
| gradual severe | 336 \| 199 | 847 \| 318 | 528 \| 290 | 446 \| 235 | 9677 \| 1337 | 1667 \| 342 |
| recurring | 1380 \| 299 | 1296 \| 315 | 1471 \| 376 | 1307 \| 316 | 13976 \| 2763 | 2117 \| 635 |
| high noise | 985 \| 551 | 1061 \| 609 | 995 \| 573 | 1006 \| 580 | 9571 \| 1820 | 928 \| 443 |
| sparse feedback | 3324 \| 1220 | 3002 \| 1227 | 3004 \| 1182 | 3194 \| 1232 | 13291 \| 2909 | 13312 \| 2878 |
| one large | 312 \| 150 | 326 \| 147 | 341 \| 149 | 310 \| 148 | 2072 \| 331 | 519 \| 172 |
| one small | 49 \| 43 | 45 \| 49 | 58 \| 51 | 55 \| 43 | 133 \| 258 | 451 \| 154 |
| one recurring | 749 \| 180 | 909 \| 180 | 900 \| 199 | 769 \| 181 | 1837 \| 338 | 1380 \| 420 |
| **mean** | 660 \| 246 | 689 \| 266 | 669 \| 262 | 653 \| 258 | 5055 \| 959 | 1860 \| 472 |

## Statistical analysis

Paired by seed; permutation p-values, Holm-adjusted within each family.

- **H1: supported.** Best setting in hindsight minus the winner: +44
  [16, 83] and +58 [37, 78] (linear abrupt and gradual mild), +157
  [61, 239] (nonlinear high noise); all p <= .002.
- **H2: not supported.** Means moved by -17, -0.1 and -58. None is
  significant (p = 1.0, 1.0, .27). Under mild linear change it is still
  worse than never adapting (+33, +65, p = .002).
- **H3: shown in 17 of 21 settings.** The four others are linear. In one,
  sparse feedback, the self-model is significantly worse (+322, p = .04).
- **H4: supported in the nonlinear environment only.** There it beats the
  schedule (-16 [-28, -6], p = .02) and `stated_only` (-13 [-20, -5],
  p = .01). Linear: -9 and +7, both p = 1.0.

Against the governor alone, over 24 settings: better in 3 (gradual severe
change in both environments, -60% and -37%; nonlinear abrupt mild change,
-49%), worse in 1, inconclusive in 20.

## Limitations

- H1 bounds only the choice among eight fixed settings, one per scenario.
  An agent could use knowledge of its delays in some other way.
- The self-model has a strong prior: a wrong answer is off by one common
  offset of assumed typical size.
- Its value estimate is myopic, and it explores far more than the
  schedule: up to about 460 trials a run against 255.
- It does not learn from its own record of being right or wrong. That
  would be the properly recursive step, but a run has few revisions to
  learn from.
- Knowing the remaining trials is an advantage over the schedule.

## Interpretation

Modelling one's own ignorance is useful where answers are hard to get
right: the nonlinear models have more coefficients and stay uncertain for
longer. In the linear environment a few retries, or none, are enough.
Provenance added a little to ordinary stated uncertainty, not a lot.

The mild linear failure is probably not about self-knowledge. There, an
outdated model still picks nearly the right action, and any relearning
costs more than it returns.

## Future experiments

- A longer-lived agent, whose self-model can be learned from its record.
- Whether a change matters to any decision, asked before responding to it.
