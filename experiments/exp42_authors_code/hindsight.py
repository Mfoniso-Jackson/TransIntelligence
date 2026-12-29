"""Experiment 42, afterwards: the rivals with their best setting on the test data
itself. Unfair to our method on purpose; it shows how much tuning matters.

Run: PYTHONPATH=. python experiments/exp42_authors_code/hindsight.py REGIONS_DIR SMPYBANDITS PARETOBANDIT LIBRARIES
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import discounted, play
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp37_real_data.run import hindsight
from experiments.exp42_authors_code import rivals, run
from experiments.exp42_authors_code.data import PAIRS, load
from experiments.exp42_authors_code.worlds import CHANGING, stateless

GRID = {
    **{f"glr bernoulli {a}": (lambda n, a=a: rivals.glr_bernoulli(*a, n)) for a in ((2, 0.1, 0.01), (2, 0.3, 0.01), (4, 0.3, 0.01), (4, 1.0, 0.01))},
    **{f"glr gauss {a}": (lambda n, a=a: rivals.glr_gauss(*a, n)) for a in ((3.0, 0.01), (10.0, 0.01), (3.0, 0.1), (10.0, 0.1))},
    **{f"dal {a}": (lambda n, a=a: rivals.dal(*a, n)) for a in ((0.4, 10.0, 0.03), (4.0, 10.0, 0.03), (0.4, 30.0, 0.03), (4.0, 30.0, 0.03), (4.0, 100.0, 0.03), (4.0, 100.0, 0.1))},
    **{f"linucb {a}": (lambda n, a=a: discounted(*a)) for a in ((0.98, 1.0), (0.99, 0.5), (0.99, 1.0), (0.995, 0.5), (0.998, 0.5), (0.998, 1.0), (0.999, 1.0))},
    "robust": run.OURS["robust"], "doubting": run.OURS["doubting"],
}


def _job(job) -> float:
    name, where, seed = job
    if where in run.PLACES:
        here = run.PLACES[where]
        n = here.domain.n_steps
        return play(GRID[name](n), here, str(where), n)["regret"] / (n - 100)
    n = run.DOMAIN_STEPS
    return play(GRID[name](n), stateless(where, n, seed), seed, n)["regret"] / (n - 100)


def main() -> None:
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[2:5]))
    for name, _, blocks in load(sys.argv[1]):
        run.PLACES.update({(name, b): here for b, here in blocks.items()})
    jobs = [(c, w, None) for w in run.PLACES for c in GRID if c != "doubting"]
    jobs += [(c, k, s) for k in CHANGING for s in run.DOMAIN_SEEDS for c in GRID if c != "robust"]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        level = {w: r["level"] for w, r in zip(run.PLACES, pool.map(hindsight, run.PLACES.values(), chunksize=1))}
    pairs, blocks = [f"{a}-{b}" for a, b in PAIRS], sorted({b for _, b in run.PLACES})

    def routes(c):
        return [mean(100 * out[c, (p, b), None] / level[p, b] for p in pairs if (p, b) in run.PLACES) for b in blocks]

    print("=== routes, block by block, % of latency: robust / linucb (0.998, 1.0) ===")
    for p in pairs:
        print(p.ljust(22) + " ".join("/".join(f"{100 * out[c, (p, b), None] / level[p, b]:.2f}" for c in ("robust", "linucb (0.998, 1.0)")) for b in blocks))

    def domains(c):
        return [mean(out[c, k, s] for k in CHANGING) for s in run.DOMAIN_SEEDS]

    for title, scores, ours in (("routes, % of latency", routes, "robust"), ("domains, mean regret per step", domains, "doubting")):
        print(f"\n=== {title} ===")
        rivals_here = [c for c in GRID if c not in ("robust", "doubting")]
        for c in sorted((*rivals_here, ours), key=lambda c: mean(scores(c))):
            print(c.ljust(32) + f"{mean(scores(c)):.4f}")
        best = [min((c for c in rivals_here if c.startswith(f)), key=lambda c: mean(scores(c))) for f in ("glr", "dal", "linucb")]
        print_family([compare(f"{ours} - {c}", scores(ours), scores(c)) for c in best])


if __name__ == "__main__":
    main()
