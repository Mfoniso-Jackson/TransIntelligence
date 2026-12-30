# Experiment 45, a correction: DAL with the detector its authors state

**In one line.** Our rebuild of DAL was too weak a rival. With the threshold the paper gives for practice, two of our "better than DAL" results on real
routes are **withdrawn**, and the lead in simulated domains stands but falls from 40% to 11% once DAL has its best settings.

## Background
Experiments 42 to 44 rebuilt DAL (Gerogiannis et al., ICML 2026), for which we found no code. Reading the main text in full, for the paper, showed two things.
- **An error of ours.** We used the long theoretical form of the detector's threshold. Section 3.2 sets log(n^(3/2) sqrt(T)) for practice: about 8 where ours was about 50
  (10 outcomes, 5000 steps). Our tuned factors of 0.03 to 0.3 fell on both sides of it.
- **An open reading.** Algorithm 1 shows the detector forced tries only. Remark 3.1 allows the inner bandit's choices too, for actions outside the covering set,
  and says that the authors' own experiments use this variant.
  Here every option is in that set. We ran both: `forced` and `all`.
  *Later note:* an automated review pointed out that the remark then adds nothing here. `forced` is DAL as stated, and `all` is **our extension**, not a reading of the paper,
  though the text and output below call both "as stated". Against `forced` the difference in domains is -58% [-65, -52]. On routes and RIPE Atlas the table already uses `forced`.

The exploration rate was as printed, and still means that forced tries are not repeated within our horizons.

## Hypothesis
None. The questions and what would follow were written down before running (`run.py`): claims that do not survive are withdrawn.

## Methodology
The four arenas of experiments 42 to 44, with the same data, seeds and scores. **All of it used before**, so this can weaken conclusions and not make new ones.

## Baselines
DAL as stated, in both readings, and twenty settings from which the best *on the test data* is taken, which is unfair to ours.

## Variables
Varied: reading, inner bonus (0.4, 4), exploration (1 to 100 times the printed rate). Same for all: outcomes, blocks, seeds, warm-up.

## Metrics
As in the original experiments: percent of the best route's latency, or of random play's regret. "Not worse": the upper limit is under 10% of the rival's regret.

## Results
Our method against the better of the two readings as stated, and against the best of twenty settings in hindsight:

| arena | ours | DAL as stated | difference | best in hindsight | difference | said before |
|---|---|---|---|---|---|---|
| domains (42) | `doubting` 7.0 | 12.4 (`all`) | -43% [-48, -39], better | 7.9 | **-11% [-18, -5]**, better | -40%, and -40% in hindsight |
| routes (42) | `robust` 0.232 | 0.309 (`forced`) | **-25% [-47, -5]**, p = .07 | 0.247 | -6% [-39, +41] | -36%, better |
| routes (43) | `floored` 0.144 | 0.229 (`forced`) | -37% [-89, -1], p = .22 | 0.216 | -34% [-49, -19], better | -40% in hindsight, better |
| RIPE Atlas (44) | `floored` 0.690 | 0.925 (`forced`) | **-26% [-51, -2]**, p = .12 | the same | the same | -44%, better |

- **Withdrawn:** "better than DAL" on the routes of experiment 42 (H1) and on RIPE Atlas (H2). "Not worse", which is what both hypotheses claimed, holds.
- **Stands:** better than DAL in simulated domains, by much less than we said if DAL is well tuned; and on the routes of experiment 43 against the hindsight setting.
- The two readings suit different worlds. Watching everything is best in domains, whose noise is Gaussian, and fails on links (1.4 to 37%), where outliers set it off again and again.
  A user would have to choose, and we cannot say which the authors intend.
- On links the best versions restart seldom or never. DAL is then a plain UCB bandit.

## Statistical analysis
Paired by block, group or seed; bootstrap 95% intervals, permutation tests, Holm over the lines printed for each arena (`output/`).

## Limitations
- Still a rebuild. The authors' code would settle the readings.
- For speed, `all` tests every tenth outcome.
- `floored` had not met the domains or routes of experiment 42 as planned tests; its numbers in those files are not results.

## Interpretation
We wrote in the paper that rivals need checking as carefully as one's own method, and had not done it here: a passage search had missed the practical setting. Nobody would have
noticed from the results, because a weak rival looks like success. The comparisons with LinUCB, GLR-klUCB (author's code) and ParetoBandit are not affected.

## Future experiments
The same comparison with the authors' code.

## Reproduce
```
PYTHONPATH=. python experiments/exp45_dal_as_stated/run.py domains
PYTHONPATH=. python experiments/exp45_dal_as_stated/run.py routes42 REGIONS_DIR     # routes43 likewise
PYTHONPATH=. python experiments/exp45_dal_as_stated/run.py atlas DIR                # 8 minutes on four cores
```
