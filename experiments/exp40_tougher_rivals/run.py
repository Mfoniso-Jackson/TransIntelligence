"""Experiment 40 -- does the manager's one advantage survive rivals built for change?

Experiment 39 left it with this: nobody has to know beforehand how fast to
forget. Here it meets, on questions and models nobody here has seen
outcomes for:

- `learns`: LinUCB that learns its own forgetting. The strongest rival in
  development, and simple.
- `pareto`: the learner of ParetoBandit, tuned; `pareto_published` has
  its authors' forgetting and bonus for a start without old records.
- `linucb`: discounted LinUCB, retuned with changes in the tuning data.

All were tuned on the same streams of SPROUT and RouterBench. There the
manager (74.52) and `learns` (74.48) were level, ahead of `linucb` (73.93) and `pareto` (73.84).
The manager had 16 settings, the others 54, 54, 81 at most, some twenty times faster to run.

The test: LLMRouterBench, 11,817 hard questions with 12 large models and
11,606 ordinary ones with 11 small models. Cut into 5 + 5 streams of 2000
that share no question. Each stream is played in 3 random orders and at 3 prices, and
averaged: the stream is the unit. Four kinds: `steady`; `decline` and `dearer`
(simulated, as in experiment 39); `topics`, the questions coming topic by
topic, which is a real change of what is asked with real answers.

Worth in points (x 100), mean of the four kinds:

H1. manager better than `learns`.
H2. manager better than `pareto`.
H3. manager better than `linucb`.

Development suggests that H2 and H3 may hold and H1 will not.

Decision, as told to the owner beforehand: an edge needs H1 and H2, both
significant after Holm's correction. If either rival matches the manager, the search for a commercial edge
in the learning method ends here, and the simplest method that is not
beaten is what to recommend for choosing models.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp40_tougher_rivals/run.py DATA_DIR
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, drifting, linucb, load, play, references
from experiments.exp40_tougher_rivals.rivals import KINDS, learns_its_forgetting, pareto, stream_of
from transintelligence.evaluation import compare_paired, holm_adjust

POOLS, LENGTH, ORDERS, SEED, SIZE, MARGIN = ("flagship", "small"), 2000, 3, 40, 6, 0.5
PLAYERS = {
    "manager": drifting(5, least_doubt=1e-3, prior_variance=0.1, own_memory=0.0),
    "learns": learns_its_forgetting(0.1, 10.0, 0.95),
    "pareto": pareto(0.999, 0.05, 30.0),
    "pareto_published": pareto(0.997, 0.05, 30.0),  # the paper does not give the ridge; 30 was best for it
    "linucb": linucb(0.998, 0.3, 30.0),
}
REFERENCES = ("best_single", "sees_everything", "random")
DATA = {}


def _job(job):
    name, pool, block, order, price, kind = job
    data, topics = DATA[pool]
    rows = blocks(len(topics), LENGTH, SEED)[block]
    rows = np.random.default_rng((SEED, block, order)).permutation(rows)
    stream = stream_of(data, topics, rows, price, kind, SIZE, order)
    return references(stream) if name == "references" else play(PLAYERS[name], stream, f"{pool}/{block}/{order}")


def main() -> None:
    for pool in POOLS:
        path = f"{sys.argv[1]}/{pool}.npz"
        DATA[pool] = load(path), np.load(path)["topic"]
    streams = [(pool, b) for pool in POOLS for b in range(len(blocks(len(DATA[pool][1]), LENGTH, SEED)))]
    jobs = [(c, *s, o, p, k) for c in (*PLAYERS, "references") for s in streams for o in range(ORDERS) for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as workers:
        raw = dict(zip(jobs, workers.map(_job, jobs, chunksize=2)))
    out = {j: v for j, v in raw.items() if j[0] != "references"}
    out |= {(r, *j[1:]): v[r] for j, v in raw.items() if j[0] == "references" for r in REFERENCES}

    def points(c: str, kinds=KINDS, pools=POOLS, prices=PRICES) -> list[float]:
        return [100 * mean(out[c, *s, o, p, k] for o in range(ORDERS) for p in prices for k in kinds) for s in streams if s[0] in pools]

    print(f"=== mean worth x 100, {len(streams)} streams ===")
    print(" " * 18 + "".join(k.rjust(10) for k in KINDS) + "".join(p.rjust(11) for p in POOLS) + "".join(f"@{p}".rjust(9) for p in PRICES) + "      all")
    for c in (*PLAYERS, *REFERENCES):
        print(c.ljust(18) + "".join(f"{mean(points(c, (k,))):10.2f}" for k in KINDS) + "".join(f"{mean(points(c, pools=(p,))):11.2f}" for p in POOLS)
              + "".join(f"{mean(points(c, prices=(p,))):9.2f}" for p in PRICES) + f"{mean(points(c)):9.2f}")

    def show(title: str, pairs) -> None:
        tests = [(label, compare_paired(a, b)) for label, a, b in pairs]
        print(f"\n=== {title}: difference in points [95% CI], Holm within this table ===")
        for (label, t), p in zip(tests, holm_adjust([t.p_value for _, t in tests])):
            verdict = "inconclusive" if p >= 0.05 else "better" if t.mean_difference > 0 else "WORSE"
            print(f"{label:<44}{t.mean_difference:+6.2f} [{t.low:+.2f}, {t.high:+.2f}]  p={p:.4f}  {verdict:<13}" + ("not worse" if t.low > -MARGIN else "NOT SHOWN"))

    show("hypotheses", [(f"H{i} manager - {r}", points("manager"), points(r)) for i, r in enumerate(("learns", "pareto", "linucb"), 1)])
    show("by kind, manager against each", [(f"{k}: manager - {r}", points("manager", (k,)), points(r, (k,))) for k in KINDS for r in ("learns", "pareto", "linucb")])
    show("others", [("manager - pareto_published", points("manager"), points("pareto_published")), ("learns - pareto", points("learns"), points("pareto")),
                    ("learns - linucb", points("learns"), points("linucb")), ("manager - best_single", points("manager"), points("best_single")),
                    ("learns - best_single", points("learns"), points("best_single"))])


if __name__ == "__main__":
    main()
