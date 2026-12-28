# Experiment 33 results: does any of it carry over to other domains?

Ran: `PYTHONPATH=. python experiments/exp33_transfer/run.py` (18 min on 4
cores). Complete output: `output/main.txt`. Settings of the outside rival:
`output/calibration.txt`.

**In short.** Mostly not. The self-model carried over: it cut regret by 24
to 27% in all three new domains. The per-action governor under it did not:
its advantage over the older governor was not significant in two domains
and reversed in the third. The two together had 28 to 113% more regret
than discounted LinUCB, a standard published method, set up at home and
not touched since. At home the same comparison goes the other way, by 42%
(linear) and 81% (nonlinear). The advantage found in experiments 30 to 32
belongs to the environments it was developed in.

## Hypothesis

Fixed, with seeds, settings and the meaning of "transfers", in commit
`015dc06`, before any governor's results in these domains were seen.

- **H1.** `per_action` beats `governor`.
- **H2.** `self_model` (per-action governor with the learned self-model
  adopted in experiment 32) beats `per_action`.
- **H3.** `self_model` beats the calibrated reset.
- **H4.** `self_model` beats `linucb_home`.
- **H5.** `self_model` is within 10% of `linucb_tuned_here`.
- **H6.** At home, over long lives, `self_model` beats `linucb_home`.

A finding transfers if it holds in at least two of three domains and is
not significantly reversed in the third.

## Background

Experiments 21 to 32 took place in one family of environments, where the
methods were also developed. None had a rival from outside the project
that explores. The master context asks whether mechanisms transfer or only
fit the domain they came from.

## Methodology

Three synthetic domains, 8000 trials each, 24 seeds. Methods keep their
home settings. A `ScalingAdapter` puts states and outcomes on the home
scale using the 60 random trials every method starts with.

| domain | what the agent chooses | how it differs from home |
|---|---|---|
| order routing | a trading venue for an order | constant drift, heavy-tailed noise in calm and turbulent spells, square-root cost |
| congestion | a route among 200 others who learn too | change comes from others reacting to what worked |
| sources | which source to trust | outcomes are right or wrong; skills fade steadily, then jump |

## Baselines

Random choice; never adapting; a hard reset with a calibrated detector;
and discounted LinUCB (Russac, Vernade and Cappé, 2019), once with its two
settings chosen at home and once chosen in the domain itself on other
seeds.

## Variables

Independent: method, domain. Controlled per seed: the domain's history,
noise and the random warm-up. Every model is linear in the state, LinUCB's
included, although no domain is. Seeds 0-23 in the domains, 900-923 at
home.

## Metrics

Cumulative regret after the warm-up, in each domain's own units; retries;
revisions.

## Results

Mean regret, lower is better:

| | order routing | congestion | sources |
|---|---|---|---|
| random | 26630 | 18901 | 2610 |
| never adapts | 7648 | 6504 | 1386 |
| calibrated reset | 6599 | 7078 | 841 |
| `governor` | 7469 | 7127 | 1233 |
| `per_action` | 6196 | 9195 | 1178 |
| `learn_moves` | 6038 | 9024 | 1111 |
| `self_model` | 4532 | 6963 | 875 |
| `self_model_learn_moves` | 4613 | 7281 | 846 |
| **LinUCB, set up at home** | **3542** | **4397** | **411** |
| LinUCB, tuned here | 3591 | 4151 | 393 |

At home, over long lives (`self_model` against `linucb_home`): linear 2425
against 4166; nonlinear 1152 against 6050.

## Statistical analysis

Paired by seed; bootstrap 95% intervals; permutation p-values,
Holm-adjusted over all 33 comparisons in the domains.

| | order routing | congestion | sources | verdict |
|---|---|---|---|---|
| H1 | -17% (p = 1) | **+29%** (p = .008) | -5% (p = 1) | does not transfer |
| H2 | **-27%** (p = .041) | **-24%** (p = .001) | **-26%** (p = .010) | **transfers** |
| H3 | **-31%** (p = .004) | -2% (p = 1) | +4% (p = 1) | does not transfer |
| H4 | **+28%** (p = .049) | **+58%** (p = .001) | **+113%** (p = .001) | reversed everywhere |
| H5, upper limit | 43% | 83% | 146% | fails everywhere |

- **H6: supported**, -42% (linear) and -81% (nonlinear), both p < .001.
- The older governor was never significantly better than never adapting,
  and was worse than the reset in `sources` (+47%, p = .001).
- `learn_moves` made no detectable difference anywhere.
- Home settings cost LinUCB at most 6% against tuning it in the domain. It
  needed no domain knowledge to win.

## Why: an exploratory look

`diagnosis.py`, written after the results, on eight development seeds
without tests. It suggests explanations and confirms none.

- **Fading old data matters most.** Without it LinUCB does about as badly
  as never adapting (6643, 4984, 1683). With it, and with its exploration
  bonus removed, it already beats everything of ours in two domains and is
  level in the third (3648, 3984, 485).
- **Fading the data of actions not tried also helps**, in congestion and
  sources. That is a kind of built-in retry: an untested answer slides
  back towards average, so the action gets another chance.
- **More evidence before revising, or shorter memory, does not close the
  gap.** The best such variant matched LinUCB in one domain out of three.
- **Unexplained:** sliding windows, which also forget, did not do well.

All three domains change a little all the time. The project's governors
look for separate, sudden changes and otherwise treat all data as equally
good. That mismatch is the leading explanation, and it is untested.

## Limitations

- Three synthetic domains, all with one-number states, a few fixed actions
  and no lasting effect of an action on the state. They test governance and
  retrying, not planning, structure inference or `AdaptiveAgent` as a whole.
- I chose the domains, knowing how the methods work.
- H1 in order routing and sources is inconclusive, not a proven tie.
- The nonlinear home comparison favours the governors, which are given the
  right functional form there; LinUCB is linear. The linear one is even.
- LinUCB is one outside rival. Others may do better still.
- These domains have now been seen. They can guide development but cannot
  serve as independent tests again.

## Interpretation

Tracking which answers are out of date looks like a mechanism that is not
tied to one kind of world. Detecting sudden changes per action is tied to
one. The results of experiments 30 and 32 stand for the worlds they were
measured in, and should be quoted with that limit.

Experiments 21 to 32 should have included a rival like this one. Its
absence made the project's methods look stronger than they are.

## Future experiments

Experiment 34: a governor that also expects gradual change, against
discounted LinUCB, on domains not used here. See
[docs/phase10-blueprint.md](../../docs/phase10-blueprint.md).
