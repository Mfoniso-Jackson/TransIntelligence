"""Experiment 42, part A: was experiment 40's rebuild of ParetoBandit's learner fair?

Its author's own code, with experiment 40's settings, on experiment 40's
streams. Those are used up as a test: this checks the rebuild and nothing else.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp42_authors_code/pareto_check.py DATA_DIR SMPYBANDITS PARETOBANDIT LIBRARIES
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, load, play
from experiments.exp40_tougher_rivals.rivals import KINDS, pareto, stream_of
from experiments.exp40_tougher_rivals.run import LENGTH, ORDERS, POOLS, SEED, SIZE
from experiments.exp42_authors_code import rivals
from transintelligence.evaluation import compare_paired

SETTINGS = (0.999, 0.05, 30.0)
PLAYERS = {"rebuilt": pareto(*SETTINGS), "author's": lambda k, size, n: rivals.AuthorsPareto(k, size, *SETTINGS)}
DATA = {}


def _job(job):
    name, pool, block, order, price, kind = job
    data, topics = DATA[pool]
    rows = np.random.default_rng((SEED, block, order)).permutation(blocks(len(topics), LENGTH, SEED)[block])
    return play(PLAYERS[name], stream_of(data, topics, rows, price, kind, SIZE, order), f"{pool}/{block}/{order}")


def main() -> None:
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[2:5]))
    for pool in POOLS:
        path = f"{sys.argv[1]}/{pool}.npz"
        DATA[pool] = load(path), np.load(path)["topic"]
    streams = [(pool, b) for pool in POOLS for b in range(len(blocks(len(DATA[pool][1]), LENGTH, SEED)))]
    jobs = [(c, *s, o, p, k) for c in PLAYERS for s in streams for o in range(ORDERS) for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))

    def points(c: str, kinds=KINDS) -> list[float]:
        return [100 * mean(out[c, *s, o, p, k] for o in range(ORDERS) for p in PRICES for k in kinds) for s in streams]

    print("mean worth x 100".ljust(18) + "".join(k.rjust(10) for k in KINDS) + "       all")
    for c in PLAYERS:
        print(c.ljust(18) + "".join(f"{mean(points(c, (k,))):10.2f}" for k in KINDS) + f"{mean(points(c)):10.2f}")
    t = compare_paired(points("author's"), points("rebuilt"))
    print(f"author's - rebuilt: {t.mean_difference:+.2f} [{t.low:+.2f}, {t.high:+.2f}], p={t.p_value:.3f}, {len(streams)} streams")


if __name__ == "__main__":
    main()
