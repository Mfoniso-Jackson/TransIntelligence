"""Experiment 43: the budget for retries, on development simulations only.

Routes with and without a slow spell near the start (worlds.py), experiment 38's simulated
links, and the generated domains, each with and without a state, on development seeds.
Rule: lowest mean logarithm of regret over the three groups, among settings that are
not over 5% worse than the manager as it was on the domains.

Run: PYTHONPATH=. python experiments/exp43_never_locked_out/calibration.py [GROUP ...] [only=TEXT,TEXT]
"""
from __future__ import annotations

import math
import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import discounted, play
from experiments.exp38_robust_on_new_routes.worlds import simulated_links
from experiments.exp42_authors_code.worlds import CHANGING, stateless
from experiments.exp43_never_locked_out.players import floored
from experiments.exp43_never_locked_out.worlds import simulated_routes

SEEDS, STEPS = range(1000, 1006), 6000
ROBUST = dict(useful_for=60, least_doubt=3e-3, outlier_limit=3.0)
DOUBTING = dict(useful_for=20, least_doubt=3e-3)
BUDGETS = (None, 3e-4, 1e-3)
PLAYERS = {
    **{f"robust, budget {b}": floored(budget=b, **ROBUST) for b in BUDGETS},
    "robust, budget 0.001, no follow-up": floored(budget=1e-3, follow_ups=0, **ROBUST),
    **{f"{n}, budget {b}, look {k}": floored(budget=b, first_look=k, **c) for n, c in (("robust", ROBUST), ("doubting", DOUBTING))
       for b in (3e-4,) for k in (10, 30, 100)},
    **{f"doubting, budget {b}": floored(budget=b, **DOUBTING) for b in BUDGETS},
    "linucb 0.98": discounted(0.98, 1.0), "linucb 0.99": discounted(0.99, 1.0),
    "linucb_away": discounted(0.995, 1.0), "linucb_long": discounted(0.998, 1.0),
}
GROUPS = {
    "routes, early spell": [("routes", True)], "routes": [("routes", False)], "links": [("links", False), ("links", True)],
    "domains": [("domain", k) for k in KINDS + LATER_KINDS if k != "still"],
    "no state": [("stateless", k) for k in CHANGING], "still": [("domain", "still")],
}


def _job(job) -> float:
    name, (group, kind), seed = job
    if group == "routes":
        where = simulated_routes(seed, 2 * STEPS, kind)
    elif group == "links":
        where = simulated_links(seed, STEPS, kind, 1500)
    else:
        where = kind if group == "domain" else stateless(kind, STEPS // 2, seed)
    n = {"routes": 2 * STEPS, "links": STEPS}.get(group, STEPS // 2)
    return play(PLAYERS[name], where, seed if group != "routes" else f"{seed}", n)["regret"]


def main() -> None:
    only = [t for a in sys.argv[1:] if a.startswith("only=") for t in a[5:].split(",")]
    groups = {g: GROUPS[g] for g in [a for a in sys.argv[1:] if not a.startswith("only=")] or GROUPS}
    players = [p for p in PLAYERS if not only or any(p.endswith(t) for t in only)]
    where = [w for ws in groups.values() for w in ws]
    jobs = [(p, w, s) for p in players for w in where for s in SEEDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))
    print("geometric mean over kinds of mean regret\n" + " " * 38 + "".join(g.rjust(21) for g in groups))
    for p in players:
        print(p.ljust(38) + "".join(f"{math.exp(mean(math.log(mean(out[p, w, s] for s in SEEDS)) for w in ws)):21.2f}" for ws in groups.values()))


if __name__ == "__main__":
    main()
