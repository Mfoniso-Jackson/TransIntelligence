"""Experiment 41 -- is it enough to test the models first?

In experiment 40 every learner ended below the best single model in
hindsight. The obvious thing to do in practice was missing: have every model
answer some sample questions, pay for it, and then

- `commit`: use the best one from then on;
- `fixed`: train a router on the sample and leave it as it is;
- `retest`: commit, and test all of them again every 1000 questions;
- `learns`, `manager`: go on learning, from the same kind of start.

Every method may buy as large a sample as suited it best in development (four data sets,
no longer unseen) and pays price x cost for each call. There, over all
kinds: manager 66.44, learns 66.31, retest 64.31, fixed 63.82, commit 63.10, best single
model in hindsight 66.46. The manager had 8 settings, the others 7, 20, 54 and 48.

The test: R2-Bench (30,799 questions, 10 models) and EmbedLLM (29,672
questions, 108 models, of which each stream gets 12 drawn at random).
Nobody here has seen their scores. 9 + 9 blocks that share no question: 300 kept
for samples, 3000 as the stream. Three prices, averaged; the block is the
unit. Kinds as in experiment 40: `steady` and `topics` have only real answers;
`decline` and `dearer` are simulated changes. (R2-Bench names no topics,
so there `topics` is another random order.) What a call cost is estimated.

Worth in points (x 100) after all bills:

H1. real answers only: manager better than each of commit, fixed, retest.
H2. all four kinds: the same.
H3. all four kinds: manager better than `learns`.

Expected from development: H1 and H2 hold, H3 does not.

Decision, as told to the owner beforehand: if testing first and then committing does as well, i.e. H1
fails for any of the three, model routing is not pursued as a product. If H1 holds
and H3 fails, going on learning is worth something, but any decent learner gives it: it is no advantage of this kernel.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp41_test_first/run.py DATA_DIR
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, load
from experiments.exp41_test_first.players import KINDS, LENGTH, SAMPLE, Commit, fixed, learns, make_world, manager, play, references, retest
from transintelligence.evaluation import compare_paired, holm_adjust

POOLS, SEED, SIZE, SUBSET, MARGIN = ("r2bench", "embedllm"), 41, 6, 12, 0.5
MANAGER = manager(5, least_doubt=1e-3, prior_variance=0.1, own_memory=0.0)
LEARNS = learns(0.03, 30.0, 0.95)
PLAYERS = {  # name: method, questions in its sample
    "manager": (MANAGER, 20),
    "learns": (LEARNS, 50),
    "commit": (Commit, 50),
    "fixed": (fixed(100.0), 200),
    "retest": (retest(1000, 20, 0.6), 50),
    "manager, no sample": (MANAGER, 0),
    "learns, no sample": (learns(0.1, 10.0, 0.95), 0),
    "learns, sample of 20": (LEARNS, 20),
}
REFERENCES = ("best_single", "random")
REAL = ("steady", "topics")
DATA = {}


def _job(job):
    name, pool, block, price, kind = job
    data, topics = DATA[pool]
    n_models = data[1].shape[1]
    models = np.sort(np.random.default_rng((SEED, block)).choice(n_models, SUBSET, replace=False)) if n_models > SUBSET else None
    world = make_world(data, topics, blocks(len(topics), SAMPLE + LENGTH, SEED)[block], price, kind, SIZE, block, models)
    if name == "references":
        return references(world)
    make, m = PLAYERS[name]
    return play(make, m, world, f"{pool}/{block}")


def main() -> None:
    for pool in POOLS:
        path = f"{sys.argv[1]}/{pool}.npz"
        DATA[pool] = load(path), np.load(path)["topic"]
    streams = [(pool, b) for pool in POOLS for b in range(len(blocks(len(DATA[pool][1]), SAMPLE + LENGTH, SEED)))]
    jobs = [(c, *s, p, k) for c in (*PLAYERS, "references") for s in streams for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as workers:
        raw = dict(zip(jobs, workers.map(_job, jobs, chunksize=2)))
    out = {j: v for j, v in raw.items() if j[0] != "references"}
    out |= {(r, *j[1:]): v[r] for j, v in raw.items() if j[0] == "references" for r in REFERENCES}

    def points(c: str, kinds=KINDS, pools=POOLS, prices=PRICES) -> list[float]:
        return [100 * mean(out[c, *s, p, k] for p in prices for k in kinds) for s in streams if s[0] in pools]

    print(f"=== mean worth x 100 after bills, {len(streams)} streams ===")
    print(" " * 22 + "".join(k.rjust(9) for k in KINDS) + "".join(p.rjust(10) for p in POOLS) + "".join(f"@{p}".rjust(8) for p in PRICES) + "     all")
    for c in (*PLAYERS, *REFERENCES):
        print(c.ljust(22) + "".join(f"{mean(points(c, (k,))):9.2f}" for k in KINDS) + "".join(f"{mean(points(c, pools=(p,))):10.2f}" for p in POOLS)
              + "".join(f"{mean(points(c, prices=(p,))):8.2f}" for p in PRICES) + f"{mean(points(c)):8.2f}")

    def show(title: str, rows) -> None:
        tests = [(f"{label}{a} - {b}", compare_paired(points(a, kinds, pools), points(b, kinds, pools))) for label, a, b, kinds, pools in rows]
        print(f"\n=== {title}: difference in points [95% CI], Holm within this table ===")
        for (label, t), p in zip(tests, holm_adjust([t.p_value for _, t in tests])):
            verdict = "inconclusive" if p >= 0.05 else "better" if t.mean_difference > 0 else "WORSE"
            print(f"{label:<54}{t.mean_difference:+6.2f} [{t.low:+.2f}, {t.high:+.2f}]  p={p:.4f}  {verdict:<13}" + ("not worse" if t.low > -MARGIN else "NOT SHOWN"))

    simple = ("commit", "fixed", "retest")
    show("hypotheses", [("H1 real answers: ", "manager", r, REAL, POOLS) for r in simple] + [("H2 all kinds: ", "manager", r, KINDS, POOLS) for r in simple]
         + [("H3 all kinds: ", "manager", "learns", KINDS, POOLS)])
    show("others", [("real answers: ", "learns", r, REAL, POOLS) for r in simple] + [("all kinds: ", "manager", "manager, no sample", KINDS, POOLS),
         ("all kinds: ", "learns", "learns, no sample", KINDS, POOLS), ("all kinds: ", "manager", "learns, sample of 20", KINDS, POOLS),
         ("real answers: ", "manager", "best_single", REAL, POOLS)] + [(f"real, {p}: ", "manager", r, REAL, (p,)) for p in POOLS for r in ("fixed", "learns")])


if __name__ == "__main__":
    main()
