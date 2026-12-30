"""Experiment 43, afterwards: is the lead on real routes robust?

1. `new`: rivals with their best setting on the test data itself, among them a plain rule nobody had tried here:
   every so often probe the option left alone longest, otherwise use the one with the best median of its last few outcomes.
2. `old`: the same comparison on the routes of experiments 38 and 42. Not fresh: experiment 42 showed the defect.

Run: PYTHONPATH=. python experiments/exp43_never_locked_out/checks.py new|old38|old42 REGIONS_DIR
"""
from __future__ import annotations

import sys
from collections import deque
from multiprocessing import get_context
from statistics import mean, median

from experiments.exp34_expecting_drift.players import WARMUP, Player, discounted, play, windowed
from experiments.exp34_expecting_drift.run import WINDOW, compare, print_family
from experiments.exp37_real_data.run import hindsight
from experiments.exp38_robust_on_new_routes import data as first
from experiments.exp42_authors_code import data as second
from experiments.exp42_authors_code import rivals
from experiments.exp43_never_locked_out import data as third
from experiments.exp43_never_locked_out.run import PLAYERS


class Prober:
    """Probe on a schedule, otherwise use the best median of late."""

    def __init__(self, actions, every: int, keep: int) -> None:
        self.every, self.t = every, 0
        self.recent = {a: deque(maxlen=keep) for a in actions}
        self.tried = dict.fromkeys(actions, -1)

    def choose(self, x, best_within):
        if self.t % self.every == 0:
            return min(self.tried, key=self.tried.get)
        sign = best_within(1.0, 1.0)
        return max((a for a in self.recent if self.recent[a]), key=lambda a: sign * median(self.recent[a]))

    def observe(self, x, action, y) -> None:
        self.t += 1
        self.recent[action].append(y)
        self.tried[action] = self.t


def prober(every: int, keep: int) -> Player:
    return Player(bandit=lambda actions: Prober(actions, every, keep))


GRID = {
    **{f"linucb {d} {b}": discounted(d, b) for d in (0.98, 0.99, 0.995, 0.998) for b in (0.5, 1.0, 2.0)},
    "window_linucb": windowed(*WINDOW),
    **{f"probe every {e}, median of {k}": prober(e, k) for e in (30, 100, 300, 1000) for k in (1, 3, 9)},
    **{f"dal {a}": rivals.dal(*a, 43200) for a in ((4.0, 10.0, 0.03), (4.0, 30.0, 0.03))},
}
PLACES: dict = {}


def _job(job) -> float:
    name, where = job
    here = PLACES[where]
    n = here.domain.n_steps
    return play(GRID[name] if name in GRID else PLAYERS[name], here, str(where), n)["regret"] / (n - WARMUP)


def main() -> None:
    which, folder = sys.argv[1:3]
    source = {"new": third, "old38": first, "old42": second}[which]
    pairs = [f"{a}-{b}" for a, b in source.PAIRS]
    for name, _, blocks in source.load(folder):
        if name in pairs:
            PLACES.update({(name, b): here for b, here in blocks.items()})
    names = ["floored", *(GRID if which == "new" else ("robust floored", "linucb 0.99", "linucb 0.995", "linucb 0.998",
                                                       "probe every 100, median of 3", "probe every 300, median of 3"))]
    jobs = [(c, w) for c in names for w in PLACES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        level = {w: r["level"] for w, r in zip(PLACES, pool.map(hindsight, PLACES.values(), chunksize=1))}
    blocks = sorted({b for _, b in PLACES})

    def score(c: str, places=pairs) -> list[float]:
        found = ([100 * out[c, (p, b)] / level[p, b] for p in places if (p, b) in PLACES] for b in blocks)
        return [mean(v) for v in found if v]

    print(f"=== {which}: regret in % of the best route's latency, all pairs, then each ===\n{' ' * 32}" + "".join(p.rjust(23) for p in pairs))
    for c in sorted(names, key=lambda c: mean(score(c))):
        print(c.ljust(32) + f"{mean(score(c)):.3f}" + "".join(f"{mean(score(c, [p])):23.3f}" for p in pairs))
    best = [min((c for c in names if c.startswith(f)), key=lambda c: mean(score(c))) for f in ("linucb", "window", "probe", "dal")
            ] if which == "new" else [c for c in names if c != "floored"]
    print_family([compare(f"floored - {c}", score("floored"), score(c)) for c in best])


if __name__ == "__main__":
    main()
