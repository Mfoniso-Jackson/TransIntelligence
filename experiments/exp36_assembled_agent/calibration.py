"""Experiment 36: settings for the outside methods, chosen on development
seeds 1000-1009 in the kinds of change named below. `outages` is left out,
as it is held out for the evaluation. The agent is not tuned at all: its
settings are those frozen in experiment 35, its inference is experiment
23's, and its horizon is where knowing the truth stops helping (4 to 8
steps, scratch check with the `truth` player).

Run: PYTHONPATH=. python experiments/exp36_assembled_agent/calibration.py
"""
from __future__ import annotations

from multiprocessing import get_context
from statistics import mean

from environments.domains.lasting import WORLDS
from experiments.exp36_assembled_agent.players import FULL, Outside, play

SEEDS, N_STEPS, KINDS = tuple(range(1000, 1010)), 2000, ("drift", "jumps", "still", "undriven", "free")
GRID = {
    "everything": [(d, b) for d in (0.98, 0.99, 0.995, 0.998) for b in (0.0, 0.25, 0.5)],
    "linucb": [(d, b) for d in (0.98, 0.99, 0.995) for b in (0.0, 0.25, 1.0)],
    "q": [(r, e) for r in (0.05, 0.1, 0.2, 0.4) for e in (0.02, 0.05)],
}
PLAYERS = {"agent": FULL, "truth": Outside("truth"), "random": Outside("random"),
           **{f"{k} {s}": Outside(k, s) for k, settings in GRID.items() for s in settings}}


def _job(job) -> float:
    return play(PLAYERS[job[0]], *job[1:], N_STEPS)["reward"]


def main() -> None:
    cells = [(w, k) for w in WORLDS for k in KINDS]
    jobs = [(c, w, k, s) for s in SEEDS for w, k in cells for c in PLAYERS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    print("regret against `truth`, as a share of random play's")
    print(" " * 24 + "".join(f"{w}/{k}".rjust(17) for w, k in cells) + "    mean")
    for c in PLAYERS:
        shares = [mean((out["truth", w, k, s] - out[c, w, k, s]) / (out["truth", w, k, s] - out["random", w, k, s]) for s in SEEDS)
                  for w, k in cells]
        print(c.ljust(24) + "".join(f"{v:17.1%}" for v in shares) + f"{mean(shares):8.1%}")


if __name__ == "__main__":
    main()
