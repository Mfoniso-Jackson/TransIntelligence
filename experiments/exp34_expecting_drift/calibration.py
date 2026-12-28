"""Settings for experiment 34, chosen on development places only: the
three domains of experiment 33 and two long-lived home worlds. Every method
gets one configuration for everywhere, chosen by the same rule: the lowest
mean of log regret over the places. Seeds 1000-1005.

Run: PYTHONPATH=. python experiments/exp34_expecting_drift/calibration.py
"""
from __future__ import annotations

import math
from itertools import product
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import DEVELOPMENT, discounted, drifting, play, windowed

SEEDS = tuple(range(1000, 1006))
N_TRIALS = 6000
BONUS = (0.25, 0.5, 1.0, 2.0, 4.0)
GRIDS = {
    "discounted LinUCB (discount, bonus)": (discounted, tuple(product((0.95, 0.98, 0.99, 0.995, 0.998), BONUS))),
    "sliding-window LinUCB (window, bonus)": (windowed, tuple(product((100, 200, 400, 800, 1600), BONUS))),
    "drifting (useful for, own memory)": (lambda u, m: drifting(u, own_memory=m), tuple(product((5, 10, 20), (0.7, 0.8, 0.9)))),
    "one rate (useful for, rate)": (lambda u, r: drifting(u, rates=(r,)), tuple(product((10,), (1e-3, 3e-3, 1e-2, 3e-2)))),
}


def _job(job) -> float:
    grid, settings, where, seed = job
    return play(GRIDS[grid][0](*settings), where, seed, N_TRIALS)["regret"]


def main() -> None:
    jobs = [(g, c, w, s) for s in SEEDS for g, (_, configs) in GRIDS.items() for c in configs for w in DEVELOPMENT]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    for g, (_, configs) in GRIDS.items():
        print(f"\n{g}\n{'':<16}" + "".join(f"{w.removeprefix('home/all/'):>15}" for w in DEVELOPMENT) + f"{'score':>9}")
        scores = {}
        for c in configs:
            row = [mean(out[g, c, w, s] for s in SEEDS) for w in DEVELOPMENT]
            scores[c] = mean(map(math.log, row))
            print(f"{str(c):<16}" + "".join(f"{v:>15.0f}" for v in row) + f"{scores[c]:>9.3f}")
        print("chosen:", min(scores, key=scores.get))


if __name__ == "__main__":
    main()
