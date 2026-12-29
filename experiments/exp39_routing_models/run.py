"""Experiment 39 -- which AI model should answer each question?

The first test on real data where context matters and options have prices.
The manager gets its `ContextForm`, developed on SPROUT, and meets RouterBench
once: 36,497 questions, 11 other models. When this was committed, nobody
here had looked at RouterBench's scores or costs, and no learner had met it.

Players see six numbers per question and only the worth (score minus price
times cost) of the model they chose. The manager and LinUCB were tuned on
the same data (calibration.py): LinUCB over about 125 settings, the manager
over 28, a run of it being some twenty times slower.

- Short lives: 12 streams of 3000 questions that share none. Three prices,
  averaged. Questions and models are real; two of three kinds of stream have a simulated
  change: the best model does badly for a while (`decline`), or costs five
  times as much from some point on (`dearer`).
- Long lives: all questions in 8 random orders. These share their
  questions, so their intervals speak of order only, not of other questions.

Worth is in points (x 100). "Not worse" means that the lower 95% limit of the difference
is above -0.5 points.

H1. short, steady: `manager` is not worse than `linucb`.
H2. short, with changes: `manager` is better than `linucb`. Change is what
    it is made for.
H3. long, steady: `manager` is better than `best_single`, the best model in
    hindsight. Otherwise routing does not pay even after 36,000 questions.

On development data manager and LinUCB were level (80.15 and 80.17), so
H1 is expected to hold and H2 is not.

Decision. An edge in this market is claimed only if H1 and H2 both hold.
Otherwise LinUCB, simpler and faster, is what to use for it.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp39_routing_models/run.py routerbench.npz
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp39_routing_models.routing import KINDS, PRICES, blocks, drifting, linucb, load, make_stream, play, references
from transintelligence.evaluation import compare_paired, holm_adjust

SHORT, LONG_ORDERS, LONG_KINDS, SEED, MARGIN = 3000, 8, ("steady", "decline"), 39, 0.5
# Numbers per question, and settings from calibration.py. `as_recommended`
# is experiment 35's configuration, untouched. `linucb_forgetting` was the
# second best LinUCB; `linucb_blind` sees no question at all.
PLAYERS = {
    "manager": (6, drifting(20, least_doubt=3e-4, prior_variance=1.0, own_memory=0.0)),
    "as_recommended": (6, drifting(20)),
    "linucb": (6, linucb(1.0, 0.1, 30.0)),
    "linucb_forgetting": (6, linucb(0.9995, 0.3, 30.0)),
    "linucb_blind": (0, linucb(1.0, 0.1, 30.0)),
}
REFERENCES = ("best_single", "sees_everything", "random")
DATA = None


def _rows(length: str, i: int):
    n = len(DATA[0])
    return blocks(n, SHORT, SEED)[i] if length == "short" else blocks(n, n, SEED + 1 + i)[0]


def _job(job):
    name, length, i, price, kind = job
    size, make = PLAYERS.get(name, (6, None))
    stream = make_stream(DATA, _rows(length, i), price, kind, size)
    return play(make, stream, f"{length}/{i}") if make else references(stream)


def main() -> None:
    global DATA
    DATA = load(sys.argv[1])
    n_short = len(blocks(len(DATA[0]), SHORT, SEED))
    worlds = [("short", i, p, k) for i in range(n_short) for p in PRICES for k in KINDS]
    worlds += [("long", i, p, k) for i in range(LONG_ORDERS) for p in PRICES for k in LONG_KINDS]
    jobs = sorted(((c, *w) for w in worlds for c in (*PLAYERS, "references")), key=lambda j: j[1] == "short")  # long ones first
    with get_context("fork").Pool(4) as pool:
        raw = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    out = {j: v for j, v in raw.items() if j[0] != "references"}
    out |= {(r, *j[1:]): v[r] for j, v in raw.items() if j[0] == "references" for r in REFERENCES}

    def points(c: str, length: str, kinds, prices=PRICES) -> list[float]:
        runs = n_short if length == "short" else LONG_ORDERS
        return [100 * mean(out[c, length, i, p, k] for p in prices for k in kinds) for i in range(runs)]

    for length, kinds in (("short", KINDS), ("long", LONG_KINDS)):
        print(f"=== {length} lives: mean worth x 100 ===")
        print(" " * 18 + "".join(k.rjust(10) for k in kinds) + "   steady at" + "".join(f"{p}".rjust(9) for p in PRICES))
        for c in (*PLAYERS, *REFERENCES):
            print(c.ljust(18) + "".join(f"{mean(points(c, length, (k,))):10.2f}" for k in kinds) + " " * 12
                  + "".join(f"{mean(points(c, length, ('steady',), (p,))):9.2f}" for p in PRICES))
        print()

    def line(label: str, ours: str, theirs: str, length: str, kinds):
        return f"{label}: {ours} - {theirs}", compare_paired(points(ours, length, kinds), points(theirs, length, kinds))

    changes = ("decline", "dearer")
    rows = [line("H1 short, steady", "manager", "linucb", "short", ("steady",)),
            line("H2 short, changes", "manager", "linucb", "short", changes),
            line("H3 long, steady", "manager", "best_single", "long", ("steady",)),
            line("long, steady", "manager", "linucb", "long", ("steady",)),
            line("long, decline", "manager", "linucb", "long", ("decline",)),
            line("long, steady", "linucb", "best_single", "long", ("steady",)),
            line("short, steady", "manager", "best_single", "short", ("steady",)),
            line("short, changes", "manager", "linucb_forgetting", "short", changes),
            line("short, all", "manager", "as_recommended", "short", KINDS),
            line("short, all", "linucb", "linucb_blind", "short", KINDS)]
    print("=== differences in points [95% CI], Holm over all lines ===")
    for (label, t), p in zip(rows, holm_adjust([t.p_value for _, t in rows])):
        verdict = "inconclusive" if p >= 0.05 else "better" if t.mean_difference > 0 else "WORSE"
        print(f"{label:<55}{t.mean_difference:+6.2f} [{t.low:+.2f}, {t.high:+.2f}]  p={p:.4f}  {verdict:<13}"
              + ("not worse" if t.low > -MARGIN else "NOT SHOWN"))


if __name__ == "__main__":
    main()
