"""Experiment 44, afterwards: is the lead robust?

1. Every setting of every rival in calibration.py plays the test runs, and the best of each family in hindsight is compared.
2. The comparison without the pair whose routes take 0.3 ms, in milliseconds instead of percent, and leaving out each group in turn.
3. In how many pairs our method is ahead, and where the lead comes from.

Run: PYTHONPATH=. python experiments/exp44_ripe_atlas/checks.py DIRECTORY
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import WARMUP, play
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp44_ripe_atlas.calibration import GRID
from experiments.exp44_ripe_atlas.data import load, references
from experiments.exp44_ripe_atlas.run import DAYS, GROUPS, START

FAMILIES = ("linucb", "window", "dal")
NAMED = ("linucb 0.99 1.0", "linucb 0.995 1.0", "linucb 0.998 1.0", "window 1000 2.0", "linucb 0.998 2.0", "dal 4.0 10.0 0.03")
NAMES = ["floored", *(c for c in GRID if c.startswith(FAMILIES))]
PLACES: dict = {}


def _load(group) -> dict:
    return load(sys.argv[1], *group, START, DAYS)


def _job(job) -> float:
    name, where = job
    here = PLACES[where]
    n = here.domain.n_steps
    return play(GRID[name](n), here, where[1], n)["regret"] / (n - WARMUP)


def main() -> None:
    with get_context("fork").Pool(4) as pool:
        for group, runs in zip(GROUPS, pool.map(_load, GROUPS, chunksize=1)):
            PLACES.update({(group[0], pair): here for pair, here in runs.items()})
    jobs = [(c, w) for c in NAMES for w in PLACES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.starmap(references, [(here, WARMUP) for here in PLACES.values()])))
    tiny = {w for w in PLACES if seen[w]["level"] < 1.0}

    def score(c: str, places=PLACES, percent: bool = True) -> list[float]:
        value = {w: (seen[w][c] if c in seen[w] else out[c, w]) * (100 / seen[w]["level"] if percent else 1.0) for w in places}
        return [mean(v for w, v in value.items() if w[0] == g) for g in sorted({w[0] for w in places})]

    rest = [w for w in PLACES if w not in tiny]
    for title, places, percent in (("all pairs, percent", PLACES, True), (f"without {len(tiny)} pair under 1 ms, percent", rest, True), ("all pairs, ms", PLACES, False)):
        print(f"=== {title} ===")
        for c in sorted((*NAMES, "last_hours_best", "best_single"), key=lambda c: mean(score(c, places, percent)))[:9]:
            print(f"  {c:<20}{mean(score(c, places, percent)):.3f}")
        print(f"  {'floored':<20}{mean(score('floored', places, percent)):.3f}")
        best = [min((c for c in NAMES if c.startswith(f)), key=lambda c: mean(score(c, places, percent))) for f in FAMILIES]
        print("best in hindsight:")
        print_family([compare(f"floored - {c}", score("floored", places, percent), score(c, places, percent)) for c in best])
        print("as named beforehand:")
        print_family([compare(f"floored - {c}", score("floored", places, percent), score(c, places, percent)) for c in NAMED])

    print("=== leaving out each group: range of the mean difference, percent ===")
    for c in NAMED:
        d = [a - b for a, b in zip(score("floored"), score(c))]
        base = score(c)
        left = [(sum(d) - x) / (sum(base) - b) for x, b in zip(d, base)]
        print(f"  {c:<20}{min(left):7.1%} to {max(left):6.1%}")

    print("=== pair by pair ===")
    quiet = [w for w in PLACES if seen[w]["best_single"] / seen[w]["level"] < 1e-3]
    for title, places in (("one route nearly always best (hindsight single within 0.1%)", quiet), ("the others", [w for w in PLACES if w not in quiet])):
        print(f"  {title}: {len(places)} pairs")
        for c in NAMED:
            ahead = sum(out["floored", w] < out[c, w] for w in places)
            print(f"    {c:<20}ours ahead in {ahead:2d}; regret, % : ours {mean(100 * out['floored', w] / seen[w]['level'] for w in places if w not in tiny):.3f}, "
                  f"theirs {mean(100 * out[c, w] / seen[w]['level'] for w in places if w not in tiny):.3f}")


if __name__ == "__main__":
    main()
