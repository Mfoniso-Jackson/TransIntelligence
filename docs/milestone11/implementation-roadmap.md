# Implementation roadmap

> **Status, 30 December 2026.** Approved. WP 0 to 6 are done: tests run on every push; the network data can be fetched
> (`experiments/real_data_screening/fetch_calm.py`); **experiment 48 ran and our manager lost** ([results](../../experiments/exp48_fresh_food/RESULTS.md)). WP 7 waits: the search for earlier work is in
> [prior-work.md](prior-work.md).

30 December 2026. **Starts only after approval.** Efforts are working time of the AI assistant in this repository, mostly computing; waiting for reviews and answers comes on top.

| WP | Work | Needs | Effort | Done when | Main risk |
|---|---|---|---|---|---|
| **0** | Close experiment 46: decide on pull request #23 | the user | minutes | merged or changed | - |
| **1** | Continuous integration; scripts that fetch the network data; README on which manager to use | 0 | under an hour | the suite runs on a push; a clean clone can fetch and rerun one real-data table | large downloads |
| **2** | Read Chen et al. (2509.18709), Krishnamurthy et al. (2102.13240) and Hong et al. (2610.32584) in full; look for code; search for earlier work on *measuring headroom before adapting* | - | about an hour | a note on each, what it rules out for us, and whether 49 is new | 49 may turn out to be known |
| **3** | Ordering environment, grid adapter, methods 1 to 9 and 11 to 13 | 2 | one to two hours | tests below pass; each rival reproduces a case worked by hand | building a weak rival, as twice before |
| **4** | Development: settings on the 299 development stores | 3 | one to two hours, computing | settings, code and design committed; expected results written down | tuning ours more than the rivals: same number of settings for each |
| **5** | **Experiment 48** on 200 held-out stores | 4, the user's go | about an hour, computing | output, statistics and write-up committed, whatever the result | - |
| **6** | Ledger, paper and findings updated | 5 | under an hour | ledger row added; nothing claimed beyond it | - |
| **7** | **Experiment 49**: headroom across three domains | 5; 2 says it is new | half a day, mostly downloads | as 4 and 5 | noise on short records |
| **8** | Monitor of assumptions, and its refutation test (50) | 7 finds places with something to win, **and a separate approval** | half a day | the six variants compared | building what a simple rule does |
| **P** | Paper: corrections from the 46 audit, outside reader, release | 0; the user | under an hour here | an outside reader has rerun one table | venue policy on AI use |
| **C** | Ten conversations with small fresh-food chains | the user | weeks, the user's | the table in [commercial validation](commercial-validation.md) is answered | - |

P and C do not depend on 1 to 8. Nothing in the code depends on C.

## Tests for work package 3

- Profit and cost differ by a constant that does not depend on the order (algebra, checked on random numbers).
- No method can reach missed demand: the environment raises if asked.
- Every method receives the same revealed outcomes for the same order.
- On stationary demand every learner approaches the best fixed order; with demand shuffled, no memory length beats another beyond noise.
- The moving quantile on the grid equals "best average profit over the last w days".
- `floored` gives the same results as before on an experiment 43 sample: no change to the library's behaviour.
- The held-out reader refuses to run until a design commit is named.

## Expected outputs

`experiments/exp48_fresh_food/` with `RESULTS.md`, scripts and `output/` (per-store scores included, a lesson from the 46 audit); one row in the ledger; one paragraph in the paper.

## Order of priority

1. Work package 0. 2. P: outside reader. 3. WP 1. 4. WP 2 to 6. 5. C. 6. WP 7. WP 8 last, if at all.

## Stop rules

- If WP 2 finds experiment 49 already done by others: cite it, and do not present 49 as new.
- If 48 shows neither H1 nor H2: no more ordering experiments with our manager.
- If 49 fails too: finish the paper and end the method work. The honest record is then the contribution.
