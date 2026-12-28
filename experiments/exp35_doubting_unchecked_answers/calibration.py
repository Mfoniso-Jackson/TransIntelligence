"""Experiment 35: how much to doubt unchecked answers. Development seeds
1000-1007 (not used by any evaluation), at home, in experiment 33's domains
and in the kinds of experiment 34, which had been seen by then.

An exploratory look at single runs came first: bad ones were those where
the method had concluded that nothing changes and stopped checking.

Run: PYTHONPATH=. python experiments/exp35_doubting_unchecked_answers/calibration.py
"""
from __future__ import annotations

import math
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import discounted, drifting, play

SEEDS, N_TRIALS = tuple(range(1000, 1008)), 4000
PLACES = ("home/any_one/linear", "home/all/nonlinear", "order_routing", "sources", "swaps", "mixed", "cycles", "still")
PLAYERS = {**{f"least doubt {v:g}": drifting(20, least_doubt=v) for v in (0.0, 1e-3, 3e-3, 1e-2)},
           "discounted LinUCB": discounted(0.98, 0.25)}


def _job(job) -> float:
    return play(PLAYERS[job[0]], job[1], job[2], N_TRIALS)["regret"]


def main() -> None:
    jobs = [(p, w, s) for s in SEEDS for w in PLACES for p in PLAYERS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    print("mean regret (worst seed)".ljust(24) + "".join(w.removeprefix("home/").rjust(18) for w in PLACES) + "   score")
    for p in PLAYERS:
        runs = [[out[p, w, s] for s in SEEDS] for w in PLACES]
        print(p.ljust(24) + "".join(f"{mean(r):.0f} ({max(r):.0f})".rjust(18) for r in runs)
              + f"{mean(math.log(mean(r)) for r in runs):8.3f}")


if __name__ == "__main__":
    main()
