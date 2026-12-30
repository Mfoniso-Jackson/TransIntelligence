"""Milestone 11: the ledger's first claim (experiments 43 and 44, against the three LinUCBs named beforehand) under other tests. Settings and data as committed there.

Run: PYTHONPATH=. python docs/milestone11/audit/check4344.py routes43|atlas DIRECTORY
"""
import sys
from multiprocessing import get_context
from statistics import mean

import numpy as np

from check46 import bca, t_test, wilcoxon
from experiments.exp34_expecting_drift.players import WARMUP, play
from experiments.exp43_never_locked_out.run import PLAYERS
from experiments.exp45_dal_as_stated import run as r45
from transintelligence.evaluation import compare_paired

NAMES = ("floored", *(n for n in PLAYERS if n.startswith("linucb")))


def _job(job) -> float:
    name, where = job
    here, seed, n, scale = r45.PLACES[where]
    return play(PLAYERS[name], here, seed, n)["regret"] / (n - WARMUP) / scale


def main() -> None:
    r45.fill(sys.argv[1], sys.argv[2])
    places = list(r45.PLACES)
    jobs = [(n, w) for n in NAMES for w in places]
    with get_context("fork").Pool(3) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    units = sorted({w[0] for w in places})
    score = {n: np.array([mean(out[n, w] for w in places if w[0] == u) for u in units]) for n in NAMES}
    print(f"{sys.argv[1]}: {len(units)} units; floored {score['floored'].mean():.3f}. p-values not adjusted")
    for n in NAMES[1:]:
        d, base = score["floored"] - score[n], score[n].mean() / 100
        low, high = bca(d)
        left = [(np.delete(d, i).mean() / np.delete(score[n], i).mean() * 100) for i in range(len(d))]
        print(f"  against {n:<14}{d.mean() / base:6.1f}%  BCa [{low / base:.0f}, {high / base:.0f}]  t p={t_test(d):.4f}  Wilcoxon p={wilcoxon(d):.4f}  sign flips p={compare_paired(score['floored'].tolist(), score[n].tolist()).p_value:.4f}"
              f"  behind in {int((d > 0).sum())}  leaving one out {min(left):.0f} to {max(left):.0f}%")


if __name__ == "__main__":
    main()
