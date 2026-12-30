"""Experiment 44, development: the rivals' settings, on the twelve screened anchors, April to June 2025.

Our method keeps experiment 43's configuration; it is run here only for expectation. Rivals are tuned on this very kind of data, which favours them.

Run: PYTHONPATH=. python experiments/exp44_ripe_atlas/calibration.py DIRECTORY
"""
from __future__ import annotations

import sys
from functools import partial
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import WARMUP, Player, discounted, play, windowed
from experiments.exp42_authors_code import rivals
from experiments.exp43_never_locked_out.run import PLAYERS
from experiments.exp44_ripe_atlas.data import load, references

GRID = {
    **{f"linucb {d} {b}": partial(lambda d, b, n: discounted(d, b), d, b) for d in (0.95, 0.98, 0.99, 0.995, 0.998, 0.999) for b in (0.5, 1.0, 2.0)},
    **{f"window {w} {b}": partial(lambda w, b, n: windowed(w, b), w, b) for w in (100, 300, 1000) for b in (0.5, 1.0, 2.0)},
    **{f"dal {a} {e} {s}": partial(rivals.dal, a, e, s) for a in (0.4, 4.0) for e in (3.0, 10.0, 30.0) for s in (0.03, 0.1)},
    **{c: partial(lambda c, n: PLAYERS[c], c) for c in ("floored", "doubting", "robust floored")},
    "random": lambda n: Player(),
}
PLACES: dict = {}


def _job(job) -> float:
    name, where = job
    here = PLACES[where]
    n = here.domain.n_steps
    return play(GRID[name](n), here, where, n)["regret"] / (n - WARMUP)


def main() -> None:
    PLACES.update(load(sys.argv[1], 0, 12, 1743465600, 90, all_pairs=True))
    managers = ("floored", "doubting", "robust floored")
    some = list(PLACES)[::4]  # the managers are slow
    jobs = [(c, w) for c in GRID for w in (some if c in managers else PLACES)]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    seen = {w: references(here, WARMUP) for w, here in PLACES.items()}

    def score(c: str, places) -> float:
        return mean(100 * (seen[w][c] if c in seen[w] else out[c, w]) / seen[w]["level"] for w in places)

    print(f"regret, % of the best route's latency: {len(PLACES)} pairs, then {len(some)} of them")
    names = [*GRID, "early_favourite", "best_single", "last_hours_best"]
    for c in sorted(names, key=lambda c: score(c, some)):
        print(c.ljust(22) + (" " * 8 if c in managers else f"{score(c, PLACES):8.3f}") + f"{score(c, some):8.3f}")


if __name__ == "__main__":
    main()
