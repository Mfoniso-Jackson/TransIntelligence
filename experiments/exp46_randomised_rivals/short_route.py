"""Experiment 46, added after the results: RIPE Atlas without its shortest route, whose percentages are extreme (as in experiment 44).

Run: PYTHONPATH=. python experiments/exp46_randomised_rivals/short_route.py DIRECTORY
"""
import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp45_dal_as_stated import run as r45
from experiments.exp46_randomised_rivals import run

RIVALS = ("own 0.995 1.0", "shared 0.995 2.0", "own 0.998 0.5", "shared 0.999 1.0")


def main() -> None:
    run.ARENA, run.SIMULATED = "atlas", False
    r45.fill("atlas", sys.argv[1])
    short = min(r45.PLACES, key=lambda w: r45.PLACES[w][3])
    places = [w for w in r45.PLACES if w != short]
    jobs = [(c, w) for c in ("floored", *RIVALS) for w in places]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(run._job, jobs, chunksize=1)))
    units = sorted({u for u, _ in places})
    score = {c: [mean(out[c, w] for w in places if w[0] == u) for u in units] for c in ("floored", *RIVALS)}
    print(f"without {short}, {100 * r45.PLACES[short][3]:.2f} ms: {len(places)} pairs, {len(units)} groups", {c: round(mean(v), 3) for c, v in score.items()})
    for part, names in (("tuned in development", RIVALS[:2]), ("best in hindsight", RIVALS[2:])):
        print(part)
        print_family([compare(f"floored - {c}", score["floored"], score[c]) for c in names])


if __name__ == "__main__":
    main()
