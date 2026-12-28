# Experiment 35 results: doubting answers that have not been checked

Ran: `PYTHONPATH=. python experiments/exp35_doubting_unchecked_answers/run.py`
(51 min on 4 cores). Complete output: `output/main.txt`. How the one new
setting was chosen: `output/calibration.txt`.

**In short.** The milestone that experiment 34 missed is reached. With one
frozen configuration, the drifting manager is not worse than discounted
LinUCB in any of ten kinds of changing domain, and better in eight. That
includes the four kinds that are new here. It also holds its ground against
the present system at home. It is now the **recommended manager**. The fix
has a price: where nothing changes, it has 14% more regret than without it.

## Hypothesis

Fixed, with settings, seeds and the recommendation rule, in commit
`9e1de28`, before evaluation. "Not worse" means that the upper 95% limit of
the difference is under 10%.

- **H1.** `doubting` is not worse than `linucb` in each of ten kinds that
  change.
- **H2.** It is significantly better in at least one.
- **H3.** It beats `drift_probe`, experiment 34's version, on average.
- **H4.** At home it is not worse than `self_model`, the present system,
  over long lives and the 12 earlier scenarios, in both environments.
- **H5.** Control: where nothing changes, it is not worse than
  `drift_probe`.

Milestone: H1 and H2. Recommendation: H4, plus not worse than `linucb` on
average over all ten kinds and over the four new ones, and significantly
worse in none.

**That rule is weaker than experiment 34's**, which required H1. It was
changed because the old rule had no place for a method that beats the
present system everywhere but falls short of the milestone. The change made
no difference: the stricter rule is met too.

## Background

Experiment 34 blamed its near miss on the quick reaction to an action's own
recent errors. **That was wrong.** Removing or damping that reaction helped
in some places and hurt in others, on development seeds. Single runs showed
the actual cause. The evidence for a rate of change comes from the actions
being taken. If the favourite happens to hold steady, the method concludes
that nothing changes and all but stops checking the others.

## Methodology

`least_doubt` sets a minimum rate at which an unchecked answer is assumed to
go stale. It adds to the uncertainty of unchecked answers and never changes
an answer. Its value, 0.003, had the best score of four on development
seeds. A second look at twelve other development seeds showed no overall
gain from it, so a benefit was not a foregone conclusion.

Four kinds of domain were added, in which only reference players had been
run when the design was fixed:

| kind | change |
|---|---|
| ramps | each option steadily improves or declines, turning round now and then |
| outages | an option fails for a while, then is exactly as good as before |
| tilts | how an option's outcome depends on the state |
| speeding up | hardly any drift at first, a lot by the end |

## Baselines

Discounted LinUCB; `linucb_away`, tuned only for domains away from home;
`drift_probe`; and, at home, `self_model`. One configuration each.

## Variables

Independent: method, kind of domain. Controlled per seed: the domain, its
noise, the warm-up. 120 seeds of 5000 trials away; 16 of 8000 for long
lives; 30 for the earlier scenarios.

## Metrics

Regret as a share of random play's in the same domain, so that no single
domain dominates. Experiment 34 judged each kind on raw regret; that check
is repeated below. Also retries and the worst seed.

## Results

Share of random play's regret, lower is better:

| | `doubting` | `drift_probe` | `linucb` | `linucb_away` |
|---|---|---|---|---|
| cycles | **8.2%** | 8.7% | 10.1% | 12.5% |
| swaps | **13.2%** | 14.6% | 13.7% | 17.4% |
| shocks | 8.8% | **8.7%** | 13.6% | 20.8% |
| bursts | **5.8%** | 5.9% | 7.8% | 8.5% |
| mixed | **11.3%** | 12.7% | 13.5% | **11.3%** |
| state irrelevant | 5.4% | **5.3%** | 7.7% | 7.9% |
| ramps (new) | **7.2%** | 9.2% | 8.1% | 7.9% |
| outages (new) | 9.0% | **8.8%** | 12.5% | 12.8% |
| tilts (new) | **10.2%** | 10.7% | 10.7% | 12.8% |
| speeding up (new) | 5.5% | **5.1%** | 7.7% | 6.6% |
| **mean of ten** | **8.5%** | 9.0% | 10.5% | 11.9% |
| still (control) | 3.8% | **3.4%** | 6.8% | 4.5% |

Mean regret at home, long lives:

| | `doubting` | `drift_probe` | `self_model` | `linucb` |
|---|---|---|---|---|
| linear | 2267 | 2276 | 2381 | 4123 |
| nonlinear | 965 | 953 | 1116 | 6070 |

## Statistical analysis

Paired by seed; bootstrap intervals; permutation tests, Holm-adjusted over
the 19 comparisons away and, separately, the six at home.

| `doubting` against `linucb` | difference | 95% interval | p |
|---|---|---|---|
| cycles | -18% | [-24, -12] | .0004 |
| swaps | -4% | [-11, 3] | .31 |
| shocks | -35% | [-43, -28] | .0004 |
| bursts | -26% | [-32, -20] | .0004 |
| mixed | -16% | [-21, -12] | .0004 |
| state irrelevant | -30% | [-36, -25] | .0004 |
| ramps | -12% | [-19, -5] | .004 |
| outages | -28% | [-32, -24] | .0004 |
| tilts | -4% | [-10, 2] | .31 |
| speeding up | -28% | [-33, -24] | .0004 |
| mean of ten | -20% | [-22, -18] | .0004 |
| mean of the four new | -18% | [-21, -16] | .0004 |

- **H1: supported**, in all ten. **H2: supported**, in eight.
- **H3: supported**, but small: -6% [-8, -4], p = .0004.
- **H4: supported** in all four. Long lives: -5% [-9, -1] linear (p = .10)
  and -14% [-16, -11] nonlinear. Earlier scenarios: -7% [-11, -3] and
  -17% [-21, -13].
- **H5: not supported. It is worse:** +14% [3, 23], p = .005.

**Afterwards: raw regret.** Repeating H1 on the same runs with raw regret, as
experiment 34 measured it, gives the same verdict in all ten kinds: better in
the same eight, inconclusive but not worse in swaps (-4% [-11, 3]) and tilts
(-6% [-12, 1]). This was not part of the committed design
(`raw_regret.py`, `output/raw_regret.txt`).

## Limitations

- **I designed the domains and the method.** Four kinds are new, but they
  come from the same generator, with the same range of actions, states,
  noise and shapes of response.
- The six earlier kinds had been used in development, on other seeds.
- States are one number, actions are few and fixed, and choices have no
  lasting effect. Feedback is always immediate away from home.
- A retry costs only the regret it causes. Where trying an option has a
  price of its own, the balance could differ.
- At home, some earlier scenarios have higher mean regret than with
  `self_model`: noise bursts (85 against 50 linear, 56 against 26
  nonlinear), abrupt mild changes (55 against 47, 54 against 20), one small
  change (29 against 19, 21 against 17), and recurring regimes (811 against
  695) and high noise (460 against 427), both linear. These were not tested
  individually.
- LinUCB is the main outside rival. Other methods for changing bandits
  might do better.

## Interpretation

**Much of the difference from experiment 34 is statistical power.** Three
times the seeds narrowed the intervals; how regret was averaged made no
difference.
Experiment 34's version is close behind here. The fix adds 6% on average.
In swaps and mixed, where experiment 34 fell short, its mean is lower than
that version's by about a tenth.

**It is a trade, not a free gain.** Doubt costs a little where the world is
still or slow, and pays where the favourite option hides change elsewhere.
Even in the still world it has 44% less regret than LinUCB.

**What the milestone does and does not say.** One frozen method now matches
or beats a standard one across ten kinds of simulated change. That is
evidence of transfer between simple, one-step, simulated problems. It is not
evidence about real data, or about actions with lasting effects.

## Future experiments

1. The assembled `AdaptiveAgent` with this manager, where actions have
   lasting effects. The [blueprint](../../docs/phase10-blueprint.md) calls
   this experiment 35; its experiments 35 to 40 each move up by one.
2. Real logged data, with rivals designed for changing bandits.
