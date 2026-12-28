"""Chooses discounted LinUCB's settings for experiment 33: at home, in
experiment 29's long-lived worlds, as the governors' were; and separately
in each new domain. Seeds 1000-1003, which no evaluation uses. The lowest
mean of log regret is taken at home, and the lowest regret elsewhere.

Run: PYTHONPATH=. python experiments/exp33_transfer/calibration.py
"""
from __future__ import annotations

import math
from itertools import product
from multiprocessing import get_context
from statistics import mean

from environments.domains import DOMAINS
from experiments.exp21_adaptive_model_revision.run import GAMMAS
from experiments.exp29_long_lived_self_model.run import PATTERNS
from experiments.exp33_transfer.linucb import home_regret
from experiments.exp33_transfer.run import simulate

GRID = tuple(product((0.95, 0.98, 0.99, 0.995, 0.998), (0.25, 0.5, 1.0, 2.0, 4.0)))
SEEDS = tuple(range(1000, 1004))


def _job(job):
    settings, where, *rest, seed = job
    return home_regret(settings, *rest, seed) if where == "home" else simulate("linucb_home", where, seed, linucb=settings)["regret"]


def main() -> None:
    settings_home = [("home", p, e) for p in PATTERNS for e in GAMMAS]
    places = [*settings_home, *((d,) for d in DOMAINS)]
    jobs = [(g, *p, s) for g in GRID for p in places for s in SEEDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))
    scores = {g: {"home": math.exp(mean(math.log(mean(out[(g, *p, s)] for s in SEEDS)) for p in settings_home)),
                  **{d: mean(out[g, d, s] for s in SEEDS) for d in DOMAINS}} for g in GRID}
    print("discount bonus   " + "".join(f"{w:>15}" for w in ("home", *DOMAINS)))
    for g in GRID:
        print(f"{g[0]:<9}{g[1]:<8}" + "".join(f"{scores[g][w]:>15.0f}" for w in ("home", *DOMAINS)))
    for w in ("home", *DOMAINS):
        print(f"chosen for {w}: {min(GRID, key=lambda g: scores[g][w])}")


if __name__ == "__main__":
    main()
