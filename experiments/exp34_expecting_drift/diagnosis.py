"""Experiment 34, afterwards: what do an action's own recent scores buy?

Exploratory. Written after the evaluation, in which `shared_only` did about
as well as `drift_probe` away from home. Development seeds, no tests.

Run: PYTHONPATH=. python experiments/exp34_expecting_drift/diagnosis.py
"""
from statistics import mean

from environments.domains import DOMAINS
from experiments.exp34_expecting_drift.players import HOME
from experiments.exp34_expecting_drift.run import run_places

SEEDS = tuple(range(1000, 1004))
NAMES = ("drift_probe", "shared_only")


def main() -> None:
    places = (*HOME, *DOMAINS)
    out = run_places(NAMES, places, SEEDS, 6000)
    print("mean regret, seeds 1000-1003".ljust(30), *(n.rjust(12) for n in NAMES))
    for w in places:
        print(w.ljust(30), *(f"{mean(out[n, w, s]['regret'] for s in SEEDS):12.0f}" for n in NAMES))


if __name__ == "__main__":
    main()
