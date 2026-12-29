"""Experiment 42: settings for the newcomers.

Everything here has been seen before: simulated links (experiment 38), the
Virginia links (37), and generated domains with the state held at zero, on
development seeds. The rule is experiment 38's: lowest mean logarithm of regret,
the three groups counting equally. A player also gets the best setting for links alone and for domains
alone, because our method has a recommended setting for each. LinUCB and our method keep
the settings they came with; they are shown for comparison.

The first grid (output/calibration_first_grid.txt) offered more exploration, and the rivals did best at its
lower edge; this one goes lower. That file's `linucb_away` line was run at a forgetting of 0.98 by mistake.

Run: PYTHONPATH=. python experiments/exp42_authors_code/calibration.py VIRGINIA_DIR SMPYBANDITS PARETOBANDIT LIBRARIES
"""
from __future__ import annotations

import math
import sys
from itertools import product
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import discounted, drifting, play
from experiments.exp38_robust_on_new_routes.calibration import slices
from experiments.exp38_robust_on_new_routes.worlds import simulated_links
from experiments.exp42_authors_code import rivals
from experiments.exp42_authors_code.worlds import CHANGING, stateless

SEEDS, SIM_STEPS, DOMAIN_STEPS = range(1000, 1004), 8000, 5000
MAKE = {  # setting -> (horizon -> player)
    **{f"glr bernoulli, spread {s} bonus {c} explore {e}": (lambda n, a=(s, c, e): rivals.glr_bernoulli(*a, n)) for s, c, e in product((2, 4), (0.1, 0.3), (0.01, 0.03, 0.1))},
    **{f"glr gauss, bonus {c} explore {e}": (lambda n, a=(c, e): rivals.glr_gauss(*a, n)) for c, e in product((0.3, 3.0, 10.0), (0.01, 0.03, 0.1))},
    "dal as printed": lambda n: rivals.dal(4.0, 1.0, 1.0, n),
    **{f"dal scaled, bonus {b} explore {e} strict {s}": (lambda n, a=(b, e, s): rivals.dal(*a, n)) for b, e, s in product((0.4, 4.0, 12.0), (3.0, 10.0, 30.0), (0.03, 0.1, 0.3))},
    **{f"average, fade {f}": (lambda n, f=f: rivals.running_average(f)) for f in (0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0)},
    "linucb_away": lambda n: discounted(0.995, 1.0),
    "linucb_long": lambda n: discounted(0.998, 1.0),
    "ours for links": lambda n: drifting(60, least_doubt=3e-3, outlier_limit=3.0),
    "ours for domains": lambda n: drifting(20, least_doubt=3e-3),
}
PLACES: dict = {}


def _job(job) -> float:
    player, (group, kind, seed) = job
    if group == "domains":
        here, n = stateless(kind, DOMAIN_STEPS, seed), DOMAIN_STEPS
    else:
        here = PLACES[group, kind, seed] if group == "virginia" else simulated_links(seed, SIM_STEPS, *kind)
        n = here.domain.n_steps
    return play(MAKE[player](n), here, f"{kind}/{seed}", n)["regret"]


def main() -> None:
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[2:5]))
    PLACES.update(slices(sys.argv[1]))
    where = [("simulated", (tail, every), s) for tail in (False, True) for every in (1500, 8000) for s in SEEDS]
    where += [("domains", k, s) for k in CHANGING for s in SEEDS] + list(PLACES)
    jobs = [(p, w) for p in MAKE for w in where]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))

    def cell(p: str, group: str) -> float:
        by_kind: dict = {}
        for w in where:
            if w[0] == group:
                by_kind.setdefault("one" if group == "virginia" else w[1], []).append(out[p, w])
        return mean(math.log(mean(v)) for v in by_kind.values())

    rows = {p: {g: cell(p, g) for g in ("simulated", "virginia", "domains")} for p in MAKE}
    for p, r in rows.items():
        r["links"], r["all"] = (r["simulated"] + r["virginia"]) / 2, mean((r["simulated"], r["virginia"], r["domains"]))
    print("geometric mean regret".ljust(48) + "".join(g.rjust(12) for g in ("simulated", "virginia", "domains", "links", "all")))
    for p, r in sorted(rows.items(), key=lambda kv: kv[1]["all"]):
        print(p.ljust(48) + "".join(f"{math.exp(v):12.2f}" for v in r.values()))
    for family in ("glr", "dal scaled", "average"):
        ours = [p for p in rows if p.startswith(family)]
        print(family, {g: min(ours, key=lambda p: rows[p][g]) for g in ("links", "domains")})


if __name__ == "__main__":
    main()
