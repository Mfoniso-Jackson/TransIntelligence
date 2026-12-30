"""Settings for experiment 48, on development stores only, at r = 0.7 on the grid. Mean cost in % of mean demand, over stores.

Fast rules use all development stores. Methods that take a millisecond a day use the first hundred stores, one product each, and are
compared there with the best fast ones.

Run: PYTHONPATH=. python experiments/exp48_fresh_food/calibration.py DEVELOPMENT.npz
"""
from __future__ import annotations

import sys
from itertools import product
from multiprocessing import get_context

import numpy as np

from experiments.exp48_fresh_food import rules
from experiments.exp48_fresh_food.data import load
from experiments.exp48_fresh_food.shop import FEEDBACK, by_store, run, score

R = 0.7
DATA: dict = {}


def families() -> dict[str, dict]:
    w, spread = DATA["weights"], DATA["spread"]
    beyond = (0.0, 0.1, 0.2, 0.4)
    return {
        "moving quantile": {f"last {n}, +{b}": lambda n=n, b=b: rules.MovingQuantile(n, b) for n, b in product((5, 7, 10, 14, 21, 28), beyond)},
        "step": {f"step {s}": lambda s=s: rules.Step(s) for s in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)},
        "regression": {f"last {n}, +{b}": lambda n=n, b=b: rules.Regression(n, b, w) for n, b in product((5, 7, 10, 14, 21, 28), beyond)},
        "discounted LinUCB": {f"{g} {b} {f}": lambda g=g, b=b, f=f: rules.LinUCB(f, g, b)
                              for g, b, f in product((0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99), (0.0, 0.3, 1.0), FEEDBACK)},
        "sliding LinUCB": {f"{n} {b} {f}": lambda n=n, b=b, f=f: rules.LinUCB(f, 1.0, b, n) for n, b, f in product((5, 7, 10, 14, 28), (0.0, 0.3), FEEDBACK)},
        "fixed step": {f"{s} {e} {f}": lambda s=s, e=e, f=f: rules.FixedStep(f, s, e) for s, e, f in product((0.1, 0.2, 0.3, 0.4), (0.0, 0.05), FEEDBACK)},
        "detect and restart": {f"width x{c}": lambda c=c: rules.DetectAndRestart(c) for c in (1.0, 0.3, 0.2, 0.1, 0.05, 0.03)},
        "DAL": {f"{b} {e} {f}": lambda b=b, e=e, f=f: rules.OneByOne(f, lambda n: rules.Dal(b, e, n)) for b, e, f in product((0.4, 4.0), (1.0, 10.0), FEEDBACK)},
        "floored": {f: lambda f=f: rules.OneByOne(f, rules.ours("floored")) for f in FEEDBACK},
        "doubting": {f: lambda f=f: rules.OneByOne(f, rules.ours("doubting")) for f in FEEDBACK},
        "governor": {f: lambda f=f: rules.OneByOne(f, rules.governor) for f in FEEDBACK},
        "context LinUCB": {f"{g} {b} {f}": lambda g=g, b=b, f=f: rules.InContext(f, lambda n, s: rules.ContextLinUCB(s, g, b, 10.0), spread)
                           for g, b, f in product((0.8, 0.9, 0.95, 0.99), (0.0, 0.3), ("smaller", "guess 1.15", "guess 1.3", "guess 1.45"))},
        "context manager": {f: lambda f=f: rules.InContext(f, rules.manager_in_context, spread) for f in ("smaller", "guess 1.15", "guess 1.3", "guess 1.45")},
    }


SLOW = ("DAL", "floored", "doubting", "governor", "context LinUCB", "context manager", "detect and restart")


def few(series: list[dict], stores: int) -> list[dict]:
    """The first product of each of the first `stores` stores."""
    first: dict[int, dict] = {}
    for s in series:
        first.setdefault(s["store"], s)
    return list(first.values())[:stores]


def _job(job):
    family, name, part = job
    series = DATA["slow"][part::4] if family in SLOW or name.startswith("~") else DATA["all"][part::4]
    rule = families()[family][name.lstrip("~")]()
    return job, by_store(score(run(rule, series, R), series, R), series), [s["store"] for s in series]


def main() -> None:
    DATA["all"] = load(sys.argv[1])
    DATA["slow"] = few(DATA["all"], 100)
    DATA["weights"] = rules.fit(DATA["all"])
    DATA["spread"] = np.concatenate([rules.features(s["discount"], s["weekday"], s["holiday"]) for s in DATA["all"]]).std(0)
    print("weights:", DATA["weights"].round(4).tolist(), "\nspread:", DATA["spread"].round(4).tolist())
    wanted = sys.argv[2:] or list(families())
    jobs = [(f, n, p) for f in wanted for n in families()[f] for p in range(4)]
    jobs.sort(key=lambda j: j[0] not in SLOW)
    jobs.sort(key=lambda j: ("context manager", "floored", "doubting", "governor").index(j[0]) if j[0] in ("context manager", "floored", "doubting", "governor") else 9)
    total: dict = {}
    with get_context("fork").Pool(4) as pool:
        for (f, n, _), scores, series in pool.imap_unordered(_job, jobs):
            add = total.setdefault((f, n), {})
            for s, v in scores.items():  # a store's products may fall into different parts
                k = series.count(s)
                a, b = add.get(s, (0.0, 0))
                add[s] = a + v * k, b + k
    result = {k: np.mean([a / b for a, b in v.values()]) for k, v in total.items()}
    for f in wanted:
        ranked = sorted((v, n) for (g, n), v in result.items() if g == f)
        print(f"\n{f}{' (100 series)' if f in SLOW else ''}")
        for v, n in ranked[:6] + [("...", "")] * (len(ranked) > 9) + ranked[max(len(ranked) - 3, 6):]:
            print(f"  {n:<24}{v if isinstance(v, str) else format(v, '6.2f')}")
    if not sys.argv[2:]:
        print("\nfast ones on the same 100 series")
        for f in wanted:
            if f not in SLOW:
                n = min((v, n) for (g, n), v in result.items() if g == f)[1]
                parts = [_job((f, "~" + n, p))[1] for p in range(4)]
                print(f"  {f:<20}{n:<24}{np.mean([v for p in parts for v in p.values()]):6.2f}")


if __name__ == "__main__":
    main()
