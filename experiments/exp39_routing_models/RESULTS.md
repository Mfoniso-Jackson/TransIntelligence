# Experiment 39: which AI model should answer each question?

**Short answer: no edge is claimed, but there is a lead to follow.** On
RouterBench, met once, the manager was clearly better than the tuned LinUCB
when a model got worse for a while, and level with it otherwise. One of the two hypotheses
needed for a claim missed its margin narrowly. And a LinUCB that forgets
faster than tuning had suggested would have done as well overall.

## Hypothesis

Set before any learner had met RouterBench (commit `31053a1`). Worth is in
points: 100 x (score minus price times cost). "Not worse": the lower 95% limit is above -0.5.

| | hypothesis | result |
|---|---|---|
| H1 | short, steady: manager not worse than LinUCB | **not shown, narrowly**: +0.32 [-0.65, +1.55] |
| H2 | short, with changes: manager better than LinUCB | **held**: +2.44 [+1.80, +3.18], p = .006 |
| H3 | long, steady: manager better than the best single model | **held**: +1.69 [+1.51, +1.85], p = .04 |

An edge was to be claimed only if H1 and H2 both held. **It is not claimed.**
By the same rule, LinUCB is what to use here: simpler, and some twenty times faster.

## Background

Experiments 37 and 38 had no context and tiny stakes. Here a router can
match the best model's quality at a fifth of the price, if it knows enough
(`docs/real-data.md`). The kernel's models took one number; they
now take several (`ContextForm`).

## Methodology

- **Context.** Six numbers per question: its hashed words, projected on the
  directions that best told SPROUT's models apart on SPROUT's training split.
  All learners get the same six.
- **Feedback.** Only the worth of the chosen model.
- **Development** on SPROUT's other splits. **Test** on RouterBench: 36,497
  questions, 11 other models, scores and costs as published.
- **Short lives:** 12 streams of 3000 questions that share none. **Long
  lives:** all questions in 8 orders. Three prices, averaged.
- **Changes are simulated** on real answers. `decline`: in the middle third
  the best model answers as badly as the weakest. `dearer`: after the first
  third it costs five times as much.

## Baselines

`linucb`, best of about 125 settings on development data; `linucb_forgetting`, the runner-up;
`linucb_blind`, without context; `as_recommended`, the manager as experiment 35
left it. `best_single` is chosen in hindsight. `sees_everything` learns from every model's answer.

## Variables

Method, stream, price, kind of change.

## Metrics

Mean worth per question after 50 random choices.

## Results

| | short: steady | decline | dearer | long: steady | decline |
|---|---|---|---|---|---|
| **manager** | 70.8 | **66.7** | 67.8 | 72.9 | **69.9** |
| `linucb` | 70.5 | 62.1 | 67.5 | 73.1 | 63.3 |
| `linucb_forgetting` | 70.8 | 63.1 | 67.9 | 73.0 | 69.2 |
| `as_recommended` | 67.7 | 64.3 | 65.2 | 71.9 | 69.3 |
| `linucb_blind` | 63.7 | 59.9 | 61.6 | 64.2 | 58.5 |
| *best single* | 71.2 | 63.7 | 66.2 | 71.2 | 63.6 |
| *sees everything* | 73.0 | 66.1 | 70.6 | 73.5 | 66.7 |
| random | 50.2 | 48.5 | 49.6 | 50.1 | 48.5 |

After the fact, LinUCB given its best setting for this very data
(`output/hindsight.txt`; discount 0.995, bonus 0.3, ridge 30): 71.2, 65.5, 68.2.
Over all kinds the manager is +0.13 [-0.26, +0.57] ahead: level.

## Statistical analysis

Paired by stream, prices and kinds averaged; Holm over ten comparisons. The
long lives share their questions, so their intervals speak of order only.

## Interpretation

- **The gain is in noticing decline**, 4.6 points over the tuned LinUCB and
  3.7 over the runner-up. When a price rose there was no gain.
- **What the manager offers is not having to know how fast to forget.** On
  development data, LinUCB did best with hardly any forgetting. On the test data
  much more would have been better, even without a change. The manager, learning its
  own rate, lost nothing by that. A LinUCB with the right setting is
  as good overall: better by about 0.4 when steady or dearer, worse by 1.3 in
  decline.
- **Context matters.** It is worth 5 points to LinUCB (p = .006), although the
  numbers were learned from other models and other questions.
- **Routing pays only with time.** After 3000 questions neither learner beats
  the best single model. Over 36,000 both do, by 1.7 and 1.9 points, though
  not at the lowest price of a dollar, where the best model alone is as good or better.
- **The recommended settings were wrong for this.** Switching off the quick
  reaction to an action's last outcomes and doubting less gained 2.7 points
  (p = .006): scores are close to yes or no, and quick reaction chases noise.

## Limitations

- Changes over time are simulated, and `decline` is severe. How often real
  models decline like this, or how much, is not in the data.
- One test dataset, of standard benchmarks with models of 2023 and 2024. The six numbers are crude; an
  embedding would do better, for every learner.
- LinUCB is the only outside learner. Routers made for this task, such as
  ParetoBandit, which also forgets, were not run.
- RouterBench is now used up as a test for this question.
- H3's p-value comes from orders of the same questions.

## Future experiments

1. Rivals made for changing conditions: ParetoBandit's method, and LinUCB with its
   forgetting rate learned the same way as the manager's.
2. A record of real changes in models' quality over time.
3. Less exploring at the start: carry over what was learned about old
   models, which is where 3000 questions are lost.
