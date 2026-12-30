# Phase 10: transfer across domains

**Status: milestone reached in simulation; on real data, a significant but small lead on network routes, repeated on independent networks.** The governors did not transfer
(experiment 33). Their simpler successor, which expects gradual change,
narrowly missed the milestone (experiment 34) and then reached it
(experiment 35). It is the recommended model manager. Inside the full agent it
also works where actions have lasting effects (experiment 36). On real
network latencies a simpler method did better (experiment 37); with a fix the
manager held its own on new real routes (experiment 38), which a second set of
routes did not repeat: discounted LinUCB is level there (experiment 42). With a
second fix it was clearly better on a third set (experiment 43), and, unchanged, on
networks outside AWS (experiment 44).

## Experiment 46: rivals that explore at random

Every linear rival so far explored by optimism, and Werge et al. (2026) found randomised versions much better in their simulations. Here two randomised
discounted bandits did not take the lead away: the manager had 21 to 24% less regret in simulated domains on new seeds, and 45 to 75% less on the two network data sets where a lead is
claimed (reused data). With the rivals tuned on the test itself, 18 to 34%. Randomising was never shown to be better than optimism. A wider grid also cuts experiment 43's lead over LinUCB with
hindsight from 49 to 40%. Choosing language models was not covered.
[Full account](../experiments/exp46_randomised_rivals/RESULTS.md).

## Experiment 44: the lead holds beyond AWS

A repeat of experiment 43 away from AWS, with nothing retuned: 65 routes between independently hosted RIPE Atlas servers, fifty days each. The manager had
32 to 42% less regret than three discounted LinUCBs and 28 to 44% less than three rivals tuned on this kind of data, all significant. With rivals tuned on the test itself the lead is
26 to 28%, not significant against DAL. It comes from the pairs where the best route changes; where one route is always best, a LinUCB with long memory does better. The gain
is 0.2 to 0.5 ms on 125. That the repair of experiment 43 is what helps is not shown here.
[Full account](../experiments/exp44_ripe_atlas/RESULTS.md).

*Corrected by [experiment 45](../experiments/exp45_dal_as_stated/RESULTS.md):* our DAL was too weak. As its authors state it, the lead over DAL on real routes and on RIPE Atlas is not significant, and in simulated domains it is 58%, 43% against an extension of ours, and 11% against that extension's best setting in hindsight.

## Experiment 43: never locked out

After a bad spell the manager could leave the best option for good (experiment 42). `BoundedRechecks` looks again soon
after a bad surprise, then ever less often, and retries every option within a small budget. On six new pairs of real
regions that halved the manager's regret (-47% [-64, -31]) and put it 62 to 70% below three discounted LinUCBs, all
significant; the lead holds, at 49%, over LinUCB tuned on the test data. In ten simulated domains it cost nothing detectable (+1.9% [-1.4, +5.1]).
It is the first significant lead over every simple rival we named on real data, from one provider, and is worth about 0.2% of latency.
[Full account](../experiments/exp43_never_locked_out/RESULTS.md).

## Experiment 42: rivals in their authors' own code

Our manager against two published methods for changing conditions, one of them in its
author's code, and ParetoBandit's own code against our rebuild. The rebuild was fair (56.23 and 56.21 points).
In simulated domains the manager had 46% less regret than GLR-klUCB and 40% less than DAL (rebuilt; no code was found),
and stayed ahead when they were tuned on the test itself. On new real routes it beat both as
tuned beforehand, but not with hindsight, and **experiment 38 was not repeated**: discounted LinUCB is level (+2.5% [-36.9, +58.8]).
One five-day block shows a defect: after a slow spell at the start, the manager never tried the best route again.
[Full account](../experiments/exp42_authors_code/RESULTS.md).

*Corrected by [experiment 45](../experiments/exp45_dal_as_stated/RESULTS.md):* our DAL was too weak. As its authors state it, the lead over DAL on real routes and on RIPE Atlas is not significant, and in simulated domains it is 58%, 43% against an extension of ours, and 11% against that extension's best setting in hindsight.

## Experiment 41: testing the models first

On about 60,000 new questions, having every AI model answer 50 samples, paying
for it and then always using the best came within half a point of the manager
where nothing was made to change (+0.49 [-0.24, +1.30], not significant). By the rule set
beforehand, **model routing is not pursued as a product**. When the best model
declined or got dearer (simulated), the manager was 4 to 6 points better than
committing. It also beat a self-tuning LinUCB, by 0.4 points; with equal samples that
lead is not significant. A follow-up with a fairer rival found that a running average, started
from 20 samples, is within half a point even then (+0.50 [+0.06, +1.07], p = .20 corrected).
[Full account](../experiments/exp41_test_first/RESULTS.md).

## Experiment 40: rivals built for change

On 23,423 new questions with 23 newer AI models, the manager beat ParetoBandit's
learner, a LinUCB that learns its own forgetting and a retuned discounted
LinUCB. By the rule set beforehand that is an edge, but a small one: about 0.6
points of 100, or 18% less loss. It was largest where nothing
changes, so knowing how fast to forget is probably not the reason. With a setting chosen in
hindsight the self-tuning LinUCB was level. Every learner stayed 2 to 3
points below the best single model in hindsight over 2000 questions, and
testing the models beforehand was not tried as a rival.
[Full account](../experiments/exp40_tougher_rivals/RESULTS.md).

## Experiment 39: choosing AI models

The manager, now able to use several numbers as context, chose among 11 AI
models for 36,497 real questions it had not been developed on. When the best
model got worse for a while (simulated), it was clearly better than a tuned
LinUCB; otherwise the two were level. It missed the margin for "not worse
when steady" narrowly, so **no edge is claimed**. A LinUCB that forgets faster
would have matched it overall: the manager's merit is not having to know that
setting. Over the long run both beat always using the best single model.
[Full account](../experiments/exp39_routing_models/RESULTS.md).

## Experiment 38: a fix, on new real routes

Two changes, a cap on what one outlier can teach and a longer view of what a
retry is worth, were tested on real routes between four AWS regions. The
revised manager was not worse than any of three LinUCB versions, by the
margin set beforehand, though significantly better than only one. Its lead
comes from two of six pairs of regions. It was 7% worse in simulated domains, so it is
recommended for one-step choices like these and is **not the default**.
[Full account](../experiments/exp38_robust_on_new_routes/RESULTS.md).

## Experiment 37: real data

The recommended manager met its targets on real AWS latencies: 30% less regret
than the LinUCB named in the hypothesis. But another simulation-tuned LinUCB
had a third less regret than the manager, reversing the order seen in
simulation, and the differences are under 1% of latency. On real clicks it
was significantly better than one of six rivals. **The simulated advantage is not confirmed on
real data.**
[Full account](../experiments/exp37_real_data/RESULTS.md).

## Experiment 36: the assembled agent, where actions have lasting effects

Two new worlds, stock-keeping and machine upkeep. Regret as a percentage of
random play's:

| | regret |
|---|---|
| the agent | **5.6** |
| without structure inference / drift handling / probing / planning | 9.1 / 16.9 / 22.0 / 64.8 |
| a simple regression on all readings, with the same planning | 8.9 (7.6 at its best in hindsight) |
| Q-learning; discounted LinUCB, one step ahead | 42.7; 68.4 |

Every part earns its place, and none costs a measurable amount where it
should be useless. The worlds were built to exercise these parts, so this
does not show how often real problems need them. Full account:
[experiment 36](../experiments/exp36_assembled_agent/RESULTS.md).

## Experiment 35: doubting answers that have not been checked

`DriftingModelManager` could conclude, from the option it was using, that
nothing changes, and stop checking the others. `least_doubt` prevents that.
One frozen configuration, 120 new seeds, ten kinds of changing domain, four
of them new:

| | result |
|---|---|
| no more than 10% worse than LinUCB in every kind (the milestone) | shown in 10 of 10: **reached** |
| significantly better than LinUCB | 8 of 10; 20% less regret on average |
| against the governor with its self-model, at home | not worse in any of four tests, better in three |
| where nothing changes, against experiment 34's version | **14% more regret**: the price of doubt |

Full account: [experiment 35](../experiments/exp35_doubting_unchecked_answers/RESULTS.md).

## Experiment 34: expecting change instead of detecting it

`DriftingModelManager` against discounted LinUCB, in generated domains that
no method had been tuned on, one frozen configuration each:

| | result |
|---|---|
| against the present system, away from home | **35% less regret** |
| against the present system, at home | **6 to 16% less** |
| against LinUCB, six kinds of changing domain | better in 2, worse in 0, inconclusive in 4 |
| no more than 10% worse than LinUCB in every kind (the milestone) | shown in 4 of 6: **missed** |

By the rule fixed in advance it is available but not the default. Full
account: [experiment 34](../experiments/exp34_expecting_drift/RESULTS.md).

## Experiment 33: the governors away from home

| finding from the home environments | in three new domains |
|---|---|
| a self-model that tracks stale answers lowers regret | **transfers**: -24 to -27% in all three |
| per-action governance beats the older governor | does not: not significant in two, reversed in one |
| the governors beat a calibrated reset | does not: one of three |
| the adopted system beats discounted LinUCB (home: -42%, -81%) | reversed: +28%, +58%, +113% |

Full account: [experiment 33](../experiments/exp33_transfer/RESULTS.md).
The plan that followed: [phase10-blueprint.md](phase10-blueprint.md).

## What was built

- `environments/domains/`: `order_routing`, `congestion` and `sources`,
  behind one small interface (`interface.py`): actions, state, expected
  outcome, step.
- `transintelligence/domains/scaling.py`: `ScalingAdapter`, the only thing
  between a domain and the kernel. It rescales states and outcomes from a
  warm-up, so settings expressed in home units keep their meaning.
- `experiments/exp33_transfer/linucb.py`: the outside rival.
- `transintelligence/meta_intelligence/drift.py`: `DriftingModelManager`, a
  `ModelManager` with a Kalman filter per action at each of several rates of
  change, serving whichever has predicted best; and `ShortLivedAnswers`,
  which lets `SelfModelInvestigator` use its growing uncertainty.
- `environments/domains/generated.py`: eleven kinds of generated domain.
- `transintelligence/planning/values.py`: `LookaheadValues`, which judges an
  action by the rewards along the way, not only by where a plan ends.
- `transintelligence/meta_intelligence/planned_investigation.py`:
  `PlannedInvestigator`, probing by what an action is worth from here on.
- `environments/domains/lasting.py`: the worlds of experiment 36.
- `experiments/exp34_expecting_drift/players.py`: one loop in which every
  method plays every place, at home or away.

## What it does not cover

States of more than one number, actions with lasting effects, planning,
structure inference, carrying *experience* from one domain to another, and
real data. "Transfer" here means that a method with frozen settings still
works, not that anything learned in one domain helped in the next.
