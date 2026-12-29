"""How many sample questions, and which settings? Every method on the same
streams of four data sets that are no longer unseen, by the same rule: mean worth after bills.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp41_test_first/calibration.py DATA_DIR simple|learns|manager
"""
from __future__ import annotations

import sys
from itertools import product
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, load
from experiments.exp41_test_first.players import KINDS, LENGTH, SAMPLE, Commit, fixed, learns, make_world, manager, play, references, retest

NAMES, SEED, STREAMS, SIZE = ("sprout", "routerbench", "flagship", "small"), 1041, 2, 6
GRIDS = {
    "simple": {(f"commit", m): Commit for m in (5, 10, 20, 30, 50, 100, 200)}
    | {(f"fixed, ridge {r}", m): fixed(r) for r in (30.0, 100.0, 300.0, 1000.0) for m in (30, 50, 100, 200, 300)}
    | {(f"retest every {e}, {n}, keep {k}", m): retest(e, n, k) for e, n, k, m in product((250, 500, 1000), (10, 20, 40), (0.3, 0.6), (20, 50, 100))},
    "learns": {(f"learns {b}, {r}, fade {f}", m): learns(b, r, f) for b, r, f, m in product((0.03, 0.1), (10.0, 30.0), (0.95, 1.0), (0, 5, 10, 20, 50, 100))},
    # Experiment 40's settings at several starts, then variations.
    "manager": {(f"manager useful {u}, doubt {d}, prior {p}", m): manager(u, least_doubt=d, prior_variance=p, own_memory=0.0)
                for u, d, p, m in ((5, 1e-3, 0.1, 0), (5, 1e-3, 0.1, 5), (5, 1e-3, 0.1, 10), (5, 1e-3, 0.1, 20), (5, 1e-3, 0.1, 50),
                                   (5, 3e-4, 0.1, 20), (20, 3e-4, 0.1, 20), (5, 1e-3, 0.03, 20))},
}
DATA = {}


def _job(job) -> float | dict[str, float]:
    family, (setting, m), name, block, price, kind = job
    data, topics = DATA[name]
    world = make_world(data, topics, blocks(len(topics), SAMPLE + LENGTH, SEED)[block], price, kind, SIZE, block)
    return references(world)[setting] if family == "references" else play(GRIDS[family][setting, m], m, world, f"{name}/{block}")


def main() -> None:
    for name in NAMES:
        path = f"{sys.argv[1]}/{name}.npz"
        DATA[name] = load(path), np.load(path)["topic"]
    family = sys.argv[2]
    players = [("references", (r, 0)) for r in ("best_single", "random")] + [(family, s) for s in GRIDS[family]]
    worlds = [(n, b, p, k) for n in NAMES for b in range(STREAMS) for p in PRICES for k in KINDS]
    jobs = [(*c, *w) for c in players for w in worlds]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))

    def cell(c, name=None, kind=None) -> float:
        return 100 * mean(out[*c, *w] for w in worlds if name in (None, w[0]) and kind in (None, w[3]))

    print("mean worth x 100, bills paid".ljust(44) + "sample" + "".join(k.rjust(9) for k in KINDS) + "".join(n[:9].rjust(11) for n in NAMES) + "     all")
    for c in players[:2] + sorted(players[2:], key=cell, reverse=True):
        print(c[1][0].ljust(44) + f"{c[1][1]:6}" + "".join(f"{cell(c, kind=k):9.2f}" for k in KINDS) + "".join(f"{cell(c, name=n):11.2f}" for n in NAMES) + f"{cell(c):8.2f}")


if __name__ == "__main__":
    main()
