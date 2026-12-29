"""After the fact: would LinUCB with another memory have done as well? It is
given the test data to choose from, which favours it. Short lives only.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp39_routing_models/hindsight.py routerbench.npz
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

import experiments.exp39_routing_models.run as run
from experiments.exp39_routing_models.routing import KINDS, PRICES, blocks, linucb, load, make_stream, play
from transintelligence.evaluation import compare_paired

GRID = {(g, b, r): linucb(g, b, r) for g in (1.0, 0.9995, 0.999, 0.998, 0.997, 0.995) for b in (0.1, 0.3) for r in (10.0, 30.0)}


def _job(job) -> float:
    setting, i, price, kind = job
    make = run.PLAYERS["manager"][1] if setting == "manager" else GRID[setting]
    return play(make, make_stream(run.DATA, run._rows("short", i), price, kind, 6), f"short/{i}")


def main() -> None:
    run.DATA = load(sys.argv[1])
    n = len(blocks(len(run.DATA[0]), run.SHORT, run.SEED))
    jobs = [(c, i, p, k) for c in ("manager", *GRID) for i in range(n) for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))

    def points(c, kinds) -> list[float]:
        return [100 * mean(out[c, i, p, k] for p in PRICES for k in kinds) for i in range(n)]

    print("discount, bonus, ridge".ljust(26) + "".join(k.rjust(10) for k in KINDS) + "      all   manager minus this, all kinds [95% CI]")
    for c in ("manager", *GRID):
        t = compare_paired(points("manager", KINDS), points(c, KINDS))
        print(str(c).ljust(26) + "".join(f"{mean(points(c, (k,))):10.2f}" for k in KINDS) + f"{mean(points(c, KINDS)):9.2f}"
              + (f"   {t.mean_difference:+.2f} [{t.low:+.2f}, {t.high:+.2f}] p={t.p_value:.4f}" if c != "manager" else ""))


if __name__ == "__main__":
    main()
