"""Experiment 42, a correction: the domain half of hindsight.py on the primary score.

hindsight.py chose the rivals' best settings by raw regret. The experiment's score is each kind's regret as a
share of random play's, which weighs kinds and seeds differently. An automated review of the pull request noticed.

Run: PYTHONPATH=. python experiments/exp42_authors_code/hindsight_shares.py SMPYBANDITS PARETOBANDIT LIBRARIES
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import Player
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp42_authors_code import rivals
from experiments.exp42_authors_code.hindsight import GRID, _job
from experiments.exp42_authors_code.run import DOMAIN_SEEDS
from experiments.exp42_authors_code.worlds import CHANGING

GRID["random"] = lambda n: Player()
NAMES = [c for c in GRID if c != "robust"]


def main() -> None:
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[1:4]))
    jobs = [(c, k, s) for c in NAMES for k in CHANGING for s in DOMAIN_SEEDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))

    def shares(c: str) -> list[float]:
        return [mean(out[c, k, s] / out["random", k, s] for k in CHANGING) for s in DOMAIN_SEEDS]

    print("=== domains, share of random play's regret ===")
    for c in sorted(NAMES, key=lambda c: mean(shares(c))):
        print(c.ljust(32) + f"{mean(shares(c)):.1%}")
    best = [min((c for c in NAMES if c.startswith(f)), key=lambda c: mean(shares(c))) for f in ("glr", "dal", "linucb")]
    print_family([compare(f"doubting - {c}", shares("doubting"), shares(c)) for c in best])


if __name__ == "__main__":
    main()
