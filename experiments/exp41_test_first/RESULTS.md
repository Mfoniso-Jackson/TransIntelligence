# Experiment 41: is it enough to test the models first?

**Short answer: where nothing is made to change, nearly.** Asking every model 50 sample
questions, paying for it and then always using the best one came within half a
point of the manager, which is not a significant difference. By the rule
set beforehand, **model routing is not pursued as a product.** When the best
model declined or got dearer, going on learning was clearly worth it.

> **Corrected afterwards.** `retest` ignored answers it had paid for, which
> made it a weak rival. A fairer one, a simple rule that keeps the leading
> model while it goes on doing well, is **not significantly behind the manager, even with
> simulated change**. See [the follow-up](#follow-up-a-fairer-retest). The text and
> tables elsewhere are as first written. The decision is unchanged, and firmer.

## Hypothesis

Set before any outcome of the test data was seen (commit `2a40254`). Worth in
points: 100 x (score minus price times cost), after all bills.

| manager better than | difference | p (Holm) | result |
|---|---|---|---|
| H1 real answers only: `commit` | +0.49 [-0.24, +1.30] | .26 | **not shown** |
| H1 `fixed` | +2.33 [+1.79, +2.92] | .0001 | held |
| H1 `retest` | +1.07 [+0.60, +1.53] | .003 | held |
| H2 all four kinds: `commit` | +2.77 [+1.82, +3.68] | .0007 | held |
| H2 `fixed` | +4.33 [+3.80, +4.87] | .0001 | held |
| H2 `retest` | +0.90 [+0.39, +1.42] | .012 | held |
| H3 all four kinds: `learns` | +0.41 [+0.13, +0.71] | .025 | held |

H1 needed all three. It fails, and with it the case for a product.
I had expected H1 to hold and H3 to fail; both came out the other way.

## Background

In experiment 40 every learner stayed below the best single model in
hindsight. The obvious practical rival, testing the models beforehand, had not been run.

## Methodology

- **Test data:** R2-Bench (30,799 questions, 10 models) and EmbedLLM (29,672
  questions, 12 of 108 models drawn at random per stream), both from RoutingCompendium
  (Varangot-Reille et al., 2026). What a call cost is **estimated** from prices, question
  length and an answer of 500 tokens; then scaled so that the dearest model averages 5 dollars per 1000 calls.
- **Streams:** 9 and 8 that share no question (the design's note says 9 and 9), each
  with 300 questions kept for samples and 3000 to answer. Three prices.
- **Bills:** every call made only to test a model costs price x cost. The
  sample's answers serve nobody.
- **Kinds:** `steady` and `topics` have only real answers. R2-Bench names no
  topics, so there `topics` is another random order. `decline` and `dearer` are simulated.
- **Development:** the four data sets of experiments 39 and 40.

## Baselines

`commit`: best on 50 sample questions, for good. `fixed`: a router
trained on 200 and left as it is. `retest`: commit after 50, then 20 questions to all
models every 1000. `learns`: experiment 40's self-tuning LinUCB after a
sample of 50. The manager starts from 20. Each sample size was the best in
development. Settings tried: 7, 20, 54, 48 and, for the manager, 8.

## Variables

Method, sample size, data set, stream, price, kind.

## Metrics

Mean worth per question after bills.

## Results

| | steady | topics | decline | dearer | all |
|---|---|---|---|---|---|
| **manager** | 58.8 | 58.4 | 57.3 | 56.5 | **57.7** |
| `learns` | 58.2 | 58.5 | 56.4 | 56.2 | 57.3 |
| `retest` | 57.5 | 57.5 | 56.4 | 56.0 | 56.8 |
| `commit` | 58.1 | 58.1 | 51.6 | 52.1 | 55.0 |
| `fixed` | 56.2 | 56.2 | 50.2 | 50.9 | 53.4 |
| manager, no sample | 57.0 | 57.4 | 56.2 | 55.9 | 56.6 |
| `learns`, no sample | 57.9 | 58.0 | 55.9 | 56.0 | 56.9 |
| *best single* | 60.1 | 60.1 | 58.3 | 58.4 | 59.2 |
| random | 43.6 | 43.6 | 42.4 | 42.6 | 43.0 |

## Statistical analysis

Paired by stream, prices and kinds averaged first; Holm over the seven hypothesis
tests. H1's interval against `commit` reaches from -0.24 to +1.30: a real
advantage of a point is not excluded, nor is none.

## Interpretation

- **Most of the value is in testing at all.** All methods are 13 to 15 points
  above random choice on real answers. What is chosen after that moves 2.5.
- **Reading the question did not pay here.** A router trained on a sample was
  worse than one model for everything, and the manager was still 1.5
  points below the best single model in hindsight. The six numbers may simply be too crude.
- **Learning on is insurance.** It costs nothing measurable while all is
  steady and saves 5 to 6 points against `commit` when the best model
  declines, or 4 when it gets dearer. But retesting now and then gives most of that: the manager is 0.9 ahead of it.
- **The manager is the best of these methods, by little.** It beat `learns`
  by 0.41 with each at its own sample, which partly reflects the smaller bill: with the same 20 questions
  the lead is 0.25 [-0.10, +0.61], not significant.
- **A small sample first seems to help the manager:** +1.1 points, bill included (p = .07 after correction).

## Follow-up: a fairer `retest`

Found by an automated review, after the results. `followup.py` was committed before its run on the
test data, but the test data were no longer unseen: this corrects a rival and is not a new
test. Outputs: `output/followup_develop.txt`, `output/followup_test.txt`. The unchanged methods
reproduced their scores.

- `retest, suggested`: the original settings, with the answers between tests added in.
- `retest, learning`: also forgets a little, and may switch at any time. Of 60 settings the best
  in development **never tests again**: 20 sample questions, then the best mean so
  far, forgetting 0.5% a step. It does not read the question.

| | steady | topics | decline | dearer | all |
|---|---|---|---|---|---|
| manager | 58.8 | 58.4 | 57.3 | 56.5 | 57.7 |
| `learns` | 58.2 | 58.5 | 56.4 | 56.2 | 57.3 |
| **`retest, learning`** | 58.6 | 58.0 | 56.2 | 56.1 | 57.2 |
| `retest`, as first run | 57.5 | 57.5 | 56.4 | 56.0 | 56.8 |
| `retest, suggested` | 57.6 | 57.2 | 52.8 | 54.4 | 55.5 |

| manager better than | real answers only | all four kinds |
|---|---|---|
| `retest, suggested` | +1.15 [+0.66, +1.66], p = .004 | +2.21 [+1.43, +2.94], p = .0007 |
| `retest, learning` | +0.28 [-0.23, +0.90], p = 1 | +0.50 [+0.06, +1.07], p = .20 |

p-values are Holm-adjusted over six comparisons. The suggested version did worse than the original: old answers of the model
in use outweigh the new tests, so it notices a decline late. Forgetting and free switching cure that.

**What changes.** "Learning on is insurance" still holds against committing for good.
But a running average gives nearly all of it. The manager's advantage over the best simple
rule is about half a point and not established, with or without change.

## Limitations

- Costs are estimated and the size of a price is my choice. With dearer calls testing costs more.
- Streams of 3000. Over longer ones a sample costs less per question and learners gain more.
- The simulated changes are severe, and how often real models change like that is unknown.
- Only crude numbers describe a question, the same for all methods.
- Scores come from benchmarks. In practice someone has to score the
  answers, all the time for a learner, once for `commit`. That is not billed, which favours the learners.

## Future experiments

None planned on routing. What would reopen the question: records of how
real models' quality moves over months, or a buyer whose own logs show such changes.
