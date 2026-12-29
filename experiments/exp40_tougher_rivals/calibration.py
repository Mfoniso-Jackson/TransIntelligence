"""Tunes every method on the same streams of SPROUT and RouterBench, by the same rule: mean worth.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp40_tougher_rivals/calibration.py DATA_DIR linucb|pareto|learns|manager
"""
from __future__ import annotations

import sys
from itertools import product
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, drifting, linucb, load, play, references
from experiments.exp40_tougher_rivals.rivals import KINDS, learns_its_forgetting, pareto, stream_of

LENGTH, SEED, STREAMS, SIZE = 2000, 1040, 3, 6
# First passes (bonus up to 1, ridge down to 1 for pareto and up to 100 for learns, fade
# up to 1) had their best settings at an edge; these grids are centred on them.
GRIDS = {
    "linucb": {f"discount {g}, bonus {b}, ridge {r}": linucb(g, b, r) for g, b, r in product((1.0, 0.999, 0.998, 0.997, 0.995, 0.99), (0.1, 0.3, 1.0), (10.0, 30.0, 100.0))},
    "pareto": {f"forget {g}, bonus {b}, ridge {r}": pareto(g, b, r) for g, b, r in product((1.0, 0.999, 0.997, 0.995, 0.99), (0.01, 0.05, 0.15), (10.0, 30.0, 100.0))},
    "learns": {f"bonus {b}, ridge {r}, fade {f}": learns_its_forgetting(b, r, f) for b, r, f in product((0.03, 0.1, 0.3), (3.0, 10.0, 30.0), (0.99, 0.95, 0.9))},
    # The first is experiment 39's. The rest vary one or two things around it.
    "manager": {f"useful {u}, doubt {d}, prior {p}, shared {s}": drifting(u, least_doubt=d, prior_variance=p, own_memory=0.0, **({} if s is None else {"shared_weight": s}))
                for u, d, p, s in ((20, 3e-4, 1.0, None), (10, 3e-4, 1.0, None), (40, 3e-4, 1.0, None), (20, 0.0, 1.0, None), (20, 1e-3, 1.0, None),
                                   (20, 3e-4, 0.1, None), (20, 3e-4, 1.0, 1.0), (10, 0.0, 1.0, None), (10, 1e-3, 1.0, None), (5, 1e-3, 1.0, None),
                                   # second pass: a narrower prior and less probing had helped
                                   (10, 3e-4, 0.1, None), (5, 3e-4, 0.1, None), (5, 1e-3, 0.1, None), (10, 1e-3, 0.1, None), (10, 3e-4, 0.03, None), (5, 3e-4, 0.03, None))},
}
DATA = {}


def _job(job) -> float:
    family, setting, name, block, price, kind = job
    data, topics = DATA[name]
    stream = stream_of(data, topics, blocks(len(topics), LENGTH, SEED)[block], price, kind, SIZE, block)
    return references(stream)[setting] if family == "references" else play(GRIDS[family][setting], stream, f"{name}/{block}")


def main() -> None:
    for name in ("sprout", "routerbench"):
        path = f"{sys.argv[1]}/{name}.npz"
        DATA[name] = load(path), np.load(path)["topic"]
    family = sys.argv[2]
    players = [("references", r) for r in ("best_single", "sees_everything", "random")] + [(family, s) for s in GRIDS[family]]
    worlds = [(n, b, p, k) for n in DATA for b in range(STREAMS) for p in PRICES for k in KINDS]
    jobs = [(*c, *w) for c in players for w in worlds]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))

    def cell(c, name=None, kind=None) -> float:
        return 100 * mean(out[*c, *w] for w in worlds if name in (None, w[0]) and kind in (None, w[3]))

    print("mean worth x 100".ljust(50) + "".join(k.rjust(9) for k in KINDS) + "".join(n[:9].rjust(11) for n in DATA) + "     all")
    for c in players[:3] + sorted(players[3:], key=cell, reverse=True):
        print(c[1].ljust(50) + "".join(f"{cell(c, kind=k):9.2f}" for k in KINDS) + "".join(f"{cell(c, name=n):11.2f}" for n in DATA) + f"{cell(c):8.2f}")


if __name__ == "__main__":
    main()
