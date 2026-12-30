"""Experiment 47: settings of the randomised rivals, on the development streams of experiments 40 and 41, by their rule: mean worth.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp47_randomised_routing/calibration.py DATA_DIR 40|41
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, load, play
from experiments.exp40_tougher_rivals import calibration as c40
from experiments.exp40_tougher_rivals.rivals import KINDS, stream_of
from experiments.exp41_test_first import calibration as c41, players as p41
from experiments.exp47_randomised_routing.rivals import FAMILIES, make

SAMPLES = (0, 20, 50)
DATA = {}


def _job(job) -> float:
    (setting, m), name, block, price, kind = job
    data, topics = DATA[name]
    if m is None:
        return play(make(setting), stream_of(data, topics, blocks(len(topics), c40.LENGTH, c40.SEED)[block], price, kind, c40.SIZE, block), f"{name}/{block}")
    world = p41.make_world(data, topics, blocks(len(topics), p41.SAMPLE + p41.LENGTH, c41.SEED)[block], price, kind, c41.SIZE, block)
    return p41.play(make(setting), m, world, f"{name}/{block}")


def main() -> None:
    first = sys.argv[2] == "40"
    names, n = (("sprout", "routerbench"), c40.STREAMS) if first else (c41.NAMES, c41.STREAMS)
    for name in names:
        path = f"{sys.argv[1]}/{name}.npz"
        DATA[name] = load(path), np.load(path)["topic"]
    settings = [(g, m) for (f, _), gs in FAMILIES.items() if first or f == "learns" for g in gs for m in ((None,) if first else SAMPLES)]
    worlds = [(d, b, p, k) for d in names for b in range(n) for p in PRICES for k in KINDS]
    jobs = [(c, *w) for c in settings for w in worlds]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))
    score = {c: 100 * mean(out[c, *w] for w in worlds) for c in settings}
    print("mean worth x 100, development (setting, questions in the sample)")
    for c in sorted(settings, key=score.get, reverse=True):
        print(f"{c[0]:<34}{str(c[1]):>5}{score[c]:9.2f}")
    print("chosen", {" ".join(f): max((c for c in settings if c[0] in gs), key=score.get) for f, gs in FAMILIES.items() if first or f[0] == "learns"})


if __name__ == "__main__":
    main()
