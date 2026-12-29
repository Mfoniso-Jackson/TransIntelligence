"""Experiment 39: settings for the manager and LinUCB alike, on SPROUT's
validation and test splits: 4 streams of 3000 questions, 3 prices, 3 kinds of
change. The score is the mean worth over all of them.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp39_routing_models/calibration.py sprout.npz [ours|calm|linucb]
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp39_routing_models.routing import KINDS, PRICES, blocks, drifting, linucb, load, make_stream, play, references

LENGTH, SEED = 3000, 1000
# A first, wider pass for LinUCB (sizes 6 and 12, discounts down to 0.99, bonuses up to 1,
# ridges 1 and 10) had its best settings at the edge this grid extends.
OURS = {(size, f"useful {u}, doubt {d}, prior {p}"): drifting(u, prior_variance=p, least_doubt=d)
        for size in (3, 6) for p in (1.0, 0.1) for u, d in ((20, 3e-3), (100, 3e-3), (100, 3e-4))}
SLOW = (0.0, 1e-5, 1e-4, 1e-3)
CALM = {"no quick reaction": dict(own_memory=0.0), "no quick reaction, slow rates": dict(own_memory=0.0, rates=SLOW, shared_weight=1.0)}
# Added after the first twelve: less doubt had helped, which pointed to reacting to noise.
OURS |= {(size, f"useful {u}, doubt {d}, {name}"): drifting(u, prior_variance=1.0, least_doubt=d, **config)
         for size in (3, 6) for u in (20, 100) for d in (0.0, 3e-4) for name, config in CALM.items()}
RIVALS = {(size, f"discount {g}, bonus {b}, ridge {r}"): linucb(g, b, r)
          for size in (1, 3, 6) for g in (1.0, 0.9995, 0.999) for b in (0.03, 0.1, 0.3) for r in (10.0, 30.0, 100.0)}
DATA = None


def _job(job) -> float:
    player, block, price, kind = job
    size = player[0]
    stream = make_stream(DATA, blocks(len(DATA[0]), LENGTH, SEED)[block], price, kind, size)
    if player[1] in ("best_single", "sees_everything", "random"):
        return references(stream)[player[1]]
    return play({**OURS, **RIVALS}[player], stream, block)


def main() -> None:
    global DATA
    DATA = load(sys.argv[1])
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    players = [(12, r) for r in ("best_single", "random")] + [(s, "sees_everything") for s in (1, 3, 6)]
    players += [c for c in OURS if which != "calm" or "quick" in c[1]] * (which != "linucb") + [*RIVALS] * (which not in ("ours", "calm"))
    worlds = [(b, p, k) for b in range(len(blocks(len(DATA[0]), LENGTH, SEED))) for p in PRICES for k in KINDS]
    jobs = [(c, *w) for c in players for w in worlds]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))
    print("mean worth x 100".ljust(48) + "".join(k.rjust(9) for k in KINDS) + "".join(f"@{p}".rjust(9) for p in PRICES) + "     all")
    for c in players:
        def cell(price=None, kind=None):
            return 100 * mean(out[c, *w] for w in worlds if price in (None, w[1]) and kind in (None, w[2]))
        print(f"{c[0]:>3} {c[1]}".ljust(48) + "".join(f"{cell(kind=k):9.2f}" for k in KINDS) + "".join(f"{cell(price=p):9.2f}" for p in PRICES) + f"{cell():8.2f}")


if __name__ == "__main__":
    main()
