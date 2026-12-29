# Experiment 40: does the manager's advantage survive rivals built for change?

**Short answer: yes, but it is small.** On questions and models it had never
met, the manager beat all three rivals, including ParetoBandit's learner and
a LinUCB that learns its own forgetting. The lead is about 0.6 points of 100. All
learners stayed below the best single model chosen in hindsight.

## Hypothesis

Set, with the decision rule, before any outcome of the test data was seen (commit `a8e63eb`). Worth
in points: 100 x (score minus price times cost), mean of four kinds of stream.

| manager better than | difference | p (Holm) | result |
|---|---|---|---|
| H1 `learns`, LinUCB that learns its forgetting | +0.62 [+0.19, +1.08] | .030 | **held** |
| H2 `pareto`, ParetoBandit's learner | +0.59 [+0.32, +0.87] | .015 | **held** |
| H3 `linucb`, discounted, retuned | +0.86 [+0.34, +1.41] | .030 | **held** |

An edge needed H1 and H2. **By that rule the manager has one over these
methods.** I had expected H1 to fail. Whether so small a lead is
worth money is another question, and not answered here.

## Background

Experiment 39 left the manager level with a LinUCB whose forgetting rate
was chosen in hindsight. If a simple method can learn that rate, or a published router
does as well, nothing is left of the advantage.

## Methodology

- **Test data:** LLMRouterBench (Li et al., 2026, arXiv 2601.07206; MIT
  licence for the authors' part), with recorded scores and costs. Two pools: 11,817 hard questions with 12
  large models; 11,606 ordinary ones with 11 small models. Costs scaled so
  that the dearest model of a pool averages 5 dollars per 1000 calls. tau2 was left
  out for want of one model.
- **Development:** SPROUT, and RouterBench, which experiment 39 had used up.
- **Streams:** 10 of 2000 questions that share none, each in 3 orders and at
  3 prices, averaged. Same six numbers per question and same feedback for all.
- **Kinds:** `steady`; `decline` and `dearer`, simulated as in experiment 39;
  `topics`, questions coming topic by topic: a real change of what is asked.

## Baselines

- `learns`: one LinUCB per forgetting rate (seven), each trusted by how well it foretold
  outcomes. Written for this experiment.
- `pareto`: algorithm 1 of ParetoBandit (Taberner-Miller, 2026, arXiv
  2604.00136), without its budget pacer, since worth already prices cost, and without
  its head start from old records, since nobody got one. So this is not a verdict on
  the whole system. `pareto_published` uses its authors' settings for a cold start.
- `linucb`: discounted LinUCB.

Settings tried: manager 16, `learns` 46, `linucb` 54, `pareto` 75 (the
note in `run.py` miscounts these). First grids whose best lay at an edge were moved.

## Variables

Method, pool, stream, order, price, kind.

## Metrics

Mean worth per question after 50 random choices.

## Results

| | steady | decline | dearer | topics | all |
|---|---|---|---|---|---|
| **manager** | **57.5** | **55.8** | **56.1** | **57.8** | **56.8** |
| `learns` | 56.5 | 55.2 | 55.6 | 57.5 | 56.2 |
| `pareto` | 56.8 | 55.1 | 55.7 | 57.2 | 56.2 |
| `pareto_published` | 55.9 | 54.5 | 54.9 | 57.3 | 55.6 |
| `linucb` | 56.2 | 54.8 | 55.2 | 57.6 | 55.9 |
| *best single* | 60.0 | 57.5 | 58.3 | 60.0 | 59.0 |
| *sees everything* | 60.3 | 58.6 | 59.1 | 60.1 | 59.5 |
| random | 48.7 | 48.0 | 47.8 | 48.7 | 48.3 |

Measured from *sees everything*, the manager loses 2.7 points and `learns`
and `pareto` 3.3: 18% less loss. It led in both pools and at all three prices.

After the fact (`hindsight.py`, one order per stream):

- Rivals given their best settings for this very data: `pareto` still behind
  by 0.54 [+0.21, +0.91]; `learns` **level**, +0.13 [-0.39, +0.65].
- Without reading the question every method loses about a point or less; the manager 1.0.

## Statistical analysis

Paired by stream, orders, prices and kinds averaged first. Holm over the three hypotheses. Ten
streams are few: by kind, only one of twelve comparisons is significant,
though all twelve point the same way.

## Interpretation

- **The explanation from experiment 39 is not what this shows.** The lead was
  largest where nothing changes (+1.0 over `learns`, not significant
  alone) and against `learns` it arose mostly in the first half of a stream.
  That suggests it wastes less while it still knows little, rather than that it
  forgets at a better speed. This was not tested directly.
- **A simple method comes close.** `learns` is some forty lines, runs many
  times faster, and with a luckier setting would have been level.
- **The start costs more than the choice of method.** After 2000 questions
  every learner is 2 to 3 points below the best single model, chosen in
  hindsight. Whoever can afford to test the models beforehand on some hundred questions
  may well do better than any of these learners. No such rival was run.
- **There is little to learn from the six numbers here:** even seeing every
  answer gains only 0.6 points over the best single model.

## Limitations

- Scores are from benchmarks, mostly right or wrong. Two of four kinds of change are simulated.
- The six numbers per question are crude; ParetoBandit uses an embedding with 25.
- Everyone starts from nothing and learns only worth. Real prices are known,
  so a real router need not learn them.
- Choosing settings favoured nobody by rule, but more settings were tried for the rivals.
- LLMRouterBench is now used up for this question.

## Future experiments

1. The obvious missing rival: test all models on a small sample first, then
   commit, or start from that sample. Give every learner the same start.
2. Better numbers per question, for every learner.
