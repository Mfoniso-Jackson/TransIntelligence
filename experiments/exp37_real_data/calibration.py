"""Experiment 37: settings for the moving average, chosen in simulation. No
method was run on the real data to choose anything. The domains are those
of the generator in which the state matters least, or not at all.
`ChangeDetectingUCB` keeps the settings its authors derive. All other
settings are those frozen in experiments 34 and 35.

Run: PYTHONPATH=. python experiments/exp37_real_data/calibration.py
"""
import math
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import Player, play
from experiments.exp37_real_data.rivals import ChangeDetectingUCB, MovingAverage

SEEDS, N_TRIALS, PLACES = range(1000, 1012), 5000, ("state_irrelevant", "mixed", "bursts", "still")
PLAYERS = {f"moving average {s}, {w}": Player(bandit=lambda actions, s=s, w=w: MovingAverage(actions, s, w))
           for s in (0.01, 0.03, 0.1) for w in (0.03, 0.1, 0.3)}
PLAYERS["change-detecting UCB"] = Player(bandit=lambda actions: ChangeDetectingUCB(actions, N_TRIALS))


def _job(job) -> float:
    return play(PLAYERS[job[0]], *job[1:], N_TRIALS)["regret"]


def main() -> None:
    jobs = [(p, w, s) for p in PLAYERS for w in PLACES for s in SEEDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))
    print(" " * 28 + "".join(w.rjust(18) for w in PLACES) + "   score")
    for p in PLAYERS:
        r = [mean(out[p, w, s] for s in SEEDS) for w in PLACES]
        print(p.ljust(28) + "".join(f"{v:18.0f}" for v in r) + f"{mean(map(math.log, r)):8.3f}")


if __name__ == "__main__":
    main()
