"""After the fact, to doubt the result. One order per stream, not three.

1. The rivals with settings chosen on the test data itself, which favours them.
2. Every method without the question (its one number set to 0): was reading it worth anything?
3. Where in a stream the manager's lead arises.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp40_tougher_rivals/hindsight.py DATA_DIR
"""
from __future__ import annotations

import sys
from itertools import product
from multiprocessing import get_context
from statistics import mean

import numpy as np

import experiments.exp40_tougher_rivals.run as run
from experiments.exp39_routing_models.routing import PRICES, blocks, linucb, load, play
from experiments.exp40_tougher_rivals.rivals import KINDS, learns_its_forgetting, pareto, stream_of
from transintelligence.evaluation import compare_paired

PARTS = 4
PLAYERS = {(name, 6): make for name, make in run.PLAYERS.items()}
PLAYERS |= {(f"{name}, blind", 1): run.PLAYERS[name] for name in ("manager", "learns", "pareto", "linucb")}
PLAYERS |= {(f"pareto {g}, {b}, {r}", 6): pareto(g, b, r) for g, b, r in product((1.0, 0.999, 0.998), (0.02, 0.05, 0.1), (30.0, 100.0))}
PLAYERS |= {(f"learns {b}, {r}, {f}", 6): learns_its_forgetting(b, r, f) for b, r, f in product((0.03, 0.1, 0.3), (10.0, 30.0, 100.0), (1.0, 0.95))}
PLAYERS |= {(f"linucb {g}, {b}, {r}", 6): linucb(g, b, r) for g, b, r in product((1.0, 0.999, 0.998), (0.1, 0.3), (30.0, 100.0))}


def _job(job):
    player, pool, block, price, kind = job
    data, topics = run.DATA[pool]
    rows = np.random.default_rng((run.SEED, block, 0)).permutation(blocks(len(topics), run.LENGTH, run.SEED)[block])
    stream = stream_of(data, topics, rows, price, kind, player[1], 0)
    if player[1] == 1:
        stream.contexts[:] = 0.0
    won = []

    class Noting:  # sees the worth of what was chosen, in order
        def __init__(self, inner):
            self.inner = inner

        def choose(self, x, t):
            a = self.inner.choose(x, t)
            won.append(stream.worth[t, a])
            return a

        def observe(self, *args):
            self.inner.observe(*args)

    play(lambda *a: Noting(PLAYERS[player](*a)), stream, f"{pool}/{block}/0")
    return [float(p.mean()) for p in np.array_split(np.array(won), PARTS)]


def main() -> None:
    for pool in run.POOLS:
        path = f"{sys.argv[1]}/{pool}.npz"
        run.DATA[pool] = load(path), np.load(path)["topic"]
    streams = [(pool, b) for pool in run.POOLS for b in range(len(blocks(len(run.DATA[pool][1]), run.LENGTH, run.SEED)))]
    jobs = [(c, *s, p, k) for c in PLAYERS for s in streams for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as workers:
        out = dict(zip(jobs, workers.map(_job, jobs, chunksize=4)))

    def points(c, kinds=KINDS, parts=range(PARTS)) -> list[float]:
        return [100 * mean(out[c, *s, p, k][q] for p in PRICES for k in kinds for q in parts) for s in streams]

    ours = ("manager", 6)
    print("method (discount or bonus, bonus or ridge, ...)".ljust(28) + "".join(k.rjust(9) for k in KINDS) + "      all   manager minus this [95% CI]        lead per quarter, all kinds")
    fixed = list(PLAYERS)[:len(run.PLAYERS) + 4]
    for c in fixed + sorted([c for c in PLAYERS if c not in fixed], key=lambda c: -mean(points(c))):
        t = compare_paired(points(ours), points(c)) if c != ours else None
        print(c[0].ljust(28) + "".join(f"{mean(points(c, (k,))):9.2f}" for k in KINDS) + f"{mean(points(c)):9.2f}"
              + (f"   {t.mean_difference:+.2f} [{t.low:+.2f}, {t.high:+.2f}] p={t.p_value:.4f}  " + "".join(f"{mean(points(ours, parts=(q,))) - mean(points(c, parts=(q,))):+7.2f}" for q in range(PARTS)) if t else ""))


if __name__ == "__main__":
    main()
