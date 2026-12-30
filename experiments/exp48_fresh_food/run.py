"""Experiment 48 -- does our manager order fresh food better than simple rules?

docs/milestone11/benchmark-specification.md fixes the question, the stores, the measure and the hypotheses. This file fixes what that left
open, after work on development stores only (calibration.py) and before any held-out store was read.

Amendments to the specification, all made before the held-out stores were opened:
1. What an evening tells about larger orders after a sell-out is a setting, open to every learner (`shop.FEEDBACK`). As specified ("all larger
   ones if nothing sold out") it is not a fair sample: larger orders are then judged on quiet days only, and learners did worse than a
   fixed order. Assuming that a sold-out day would have sold 1.3 times the order was best for ours, and for the LinUCBs. It is a guess.
2. The moving quantile allows for sold-out days by the Kaplan-Meier estimate. Taking sales for demand would have made it a weak rival.
3. The regression takes out price, weekday and holiday and then uses the same moving quantile.
4. The governor gets a state that alternates and means nothing, since it cannot fit models without one.
5. Error and calibration of predicted profits are not measured, nor a price per change of rule: no method here changes rules by itself but the governor.

With that guess every order is updated every evening, so nothing is left to explore: LinUCB's bonus does nothing, `floored` equals
`doubting`, and the fixed step equals LinUCB. What is compared is how each forgets.

Primary, r = 0.7, on the grid, one mean per store:
H1. `floored` costs less than `linucb`, the best of methods 3, 4, 9, 11 and 12 on development stores. It matters if by 5% or more.
Secondary:
H2. `floored` is not worse than `linucb`: upper limit of the difference under 5% of its cost.
H3. hindsight switching among memory lengths gains no more than its placebo (headroom.py).
H4. `regression`, any quantity, costs less than each of `linucb`, `quantile free` and `step free`, which do not use price and weekday.

Expected: on development stores `floored` cost 17.7 and `linucb` 16.6 (100 series), so H1 and H2 should fail, `floored` being about 7% worse.
H4 should hold. Decision as in the specification: with neither H1 nor H2, our manager is not used for ordering, and the paper says so.

Run: PYTHONPATH=. python experiments/exp48_fresh_food/run.py HELD_OUT.npz [STORES, for a rehearsal]
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.exp48_fresh_food import rules
from experiments.exp48_fresh_food.calibration import few
from experiments.exp48_fresh_food.data import WARMUP, load
from experiments.exp48_fresh_food.shop import GRID, by_store, run, score
from transintelligence.evaluation import compare_paired, holm_adjust

# From development stores (output/calibration.txt).
WEIGHTS = (-0.988, -0.1161, -0.0486, 0.1623, 0.1671, -0.0308, -0.0247, 0.0141)
SPREAD = (0.1337, 0.5406, 0.5463, 0.5364, 0.5265, 0.5284, 0.526, 0.4653)
GUESS = "guess 1.3"
METHODS = {
    # name: (on the grid?, all products or one per store?, rule)
    "floored": (True, True, lambda: rules.OneByOne(GUESS, rules.ours("floored"))),
    "doubting": (True, False, lambda: rules.OneByOne(GUESS, rules.ours("doubting"))),
    "governor": (True, False, lambda: rules.OneByOne("guess 1.6", rules.governor)),
    "linucb": (True, True, lambda: rules.LinUCB(GUESS, 0.8, 0.3)),
    "linucb slow": (True, True, lambda: rules.LinUCB(GUESS, 0.95, 0.3)),
    "linucb as in 43": (True, True, lambda: rules.LinUCB(GUESS, 0.99, 1.0)),
    "sliding linucb": (True, True, lambda: rules.LinUCB(GUESS, 1.0, 0.3, 7)),
    "fixed step": (True, True, lambda: rules.FixedStep(GUESS, 0.2, 0.05)),
    "quantile": (True, True, lambda: rules.MovingQuantile(7, 0.2)),
    "step": (True, True, lambda: rules.Step(0.3)),
    "regression on grid": (True, True, lambda: rules.Regression(10, 0.2, WEIGHTS)),
    "dal": (True, True, lambda: rules.OneByOne("guess 1.6", lambda n: rules.Dal(4.0, 1.0, n))),
    "restart as stated": (True, True, lambda: rules.DetectAndRestart(1.0)),
    "restart tuned": (True, True, lambda: rules.DetectAndRestart(0.2)),
    "fixed from warm-up": (True, True, rules.Always),
    "random": (True, True, rules.Random),
    "quantile free": (False, True, lambda: rules.MovingQuantile(7, 0.2)),
    "step free": (False, True, lambda: rules.Step(0.3)),
    "regression": (False, True, lambda: rules.Regression(10, 0.2, WEIGHTS)),
    "manager in context": (True, False, lambda: rules.InContext(GUESS, rules.manager_in_context, SPREAD)),
    "linucb in context": (True, False, lambda: rules.InContext("guess 1.45", lambda n, s: rules.ContextLinUCB(s, 0.95, 0.3, 10.0), SPREAD)),
}
MAIN = ("floored", "linucb", "sliding linucb", "quantile", "step", "quantile free", "step free", "regression", "fixed from warm-up")
OTHER_GUESSES = ("own", "smaller", "guess 1.15", "guess 1.45", "guess 1.6")
PARTS = 8
DATA: dict = {}


def _job(job):
    name, r, which, part = job
    series = DATA[which][part::PARTS]
    if name.startswith("floored, "):
        grid, rule = True, rules.OneByOne(name.split(", ")[1], rules.ours("floored"))
    else:
        grid, _, make = METHODS[name]
        rule = make()
    began = time.perf_counter()
    orders = run(rule, series, r, grid)
    spent = time.perf_counter() - began
    return job, score(orders, series, r).tolist(), details(orders, series), spent


def details(orders, series) -> list[tuple]:
    """Per series: units missed and left over, % of mean demand; share of days on which the order changed; and the cost by quarter of its
    28-day blocks, from those in which mean demand moved least to those in which it moved most, at r = 0.7."""
    rows = []
    for q, s in zip(orders, series):
        d = s["demand"][WARMUP:]
        q = q[:len(d)]
        c = 100 * (0.7 * np.maximum(d - q, 0) + 0.3 * np.maximum(q - d, 0)) / d.mean()
        n = len(d) // 28
        level = np.array([s["demand"][i * 28:(i + 1) * 28].mean() for i in range(n + 1)])
        moved = np.abs(np.log((level[1:] + 0.05) / (level[:-1] + 0.05)))
        quarter = [c[:n * 28].reshape(n, 28).mean(1)[p].mean() for p in np.array_split(np.argsort(moved, kind="stable"), 4)]
        rows.append((100 * np.maximum(d - q, 0).mean() / d.mean(), 100 * np.maximum(q - d, 0).mean() / d.mean(), np.mean(q[1:] != q[:-1]), *quarter))
    return rows


def best_fixed(series, r) -> np.ndarray:
    return np.array([min(score(np.full((1, len(s["demand"]) - WARMUP), g), [s], r)[0] for g in GRID) for s in series])


def table(names, results, series, r, which) -> dict:
    return {n: by_store(np.array(results[n, r, which]), series[which]) for n in names if (n, r, which) in results}


def line(label, a: dict, b: dict):
    stores = sorted(a)
    x, y = [a[s] for s in stores], [b[s] for s in stores]
    c, base = compare_paired(x, y), np.mean(y) / 100
    d = np.array(x) - np.array(y)
    half = 2.6 * d.std(ddof=1) / len(d) ** 0.5  # a 99% interval, about
    return label, c.mean_difference / base, c.low / base, c.high / base, (d.mean() - half) / base, (d.mean() + half) / base, float(np.mean(d < 0)), c.p_value


def show(rows, adjusted=None) -> None:
    for i, (label, m, low, high, l99, h99, share, p) in enumerate(rows):
        print(f"{label:<58}{m:+6.1f}% [{low:+.1f}, {high:+.1f}]  t, 99%: [{l99:+.1f}, {h99:+.1f}]  cheaper in {share:4.0%} of stores  p={p if adjusted is None else adjusted[i]:.5f}")


def main() -> None:
    DATA["whole days"] = load(sys.argv[1])
    DATA["all days, estimated"] = load(sys.argv[1], "all_")
    if len(sys.argv) > 2:
        keep = set(sorted({s["store"] for s in DATA["whole days"]})[:int(sys.argv[2])])
        for k in DATA:
            DATA[k] = [s for s in DATA[k] if s["store"] in keep]
    whole, every = DATA["whole days"], DATA["all days, estimated"]
    DATA["one per store"] = few(whole, 10 ** 6)
    print(f"{len({s['store'] for s in whole})} stores, {len({s['city'] for s in whole})} cities, {len(whole)} series, {sum(len(s['demand']) - WARMUP for s in whole)} days to order for")
    jobs = [(n, 0.7, "whole days" if every_one else "one per store", p) for n, (_, every_one, _) in METHODS.items() for p in range(PARTS)]
    jobs += [(n, r, "whole days", p) for n in MAIN for r in (0.5, 0.9) for p in range(PARTS)]
    jobs += [(n, 0.7, "all days, estimated", p) for n in MAIN for p in range(PARTS)]
    jobs += [(n, 0.7, "one per store", p) for n in ("floored", "linucb", "regression on grid", *(f"floored, {g}" for g in OTHER_GUESSES)) for p in range(PARTS)]
    jobs.sort(key=lambda j: j[0] in ("manager in context", "governor") or j[0].startswith(("floored", "doubting")), reverse=True)
    results: dict = {}
    more: dict = {}
    seconds: dict = {}
    with get_context("fork").Pool(4) as pool:
        for (n, r, which, p), scores, extra, spent in pool.imap_unordered(_job, jobs):
            results.setdefault((n, r, which), [0.0] * len(DATA[which]))[p::PARTS] = scores
            more.setdefault((n, r, which), [None] * len(DATA[which]))[p::PARTS] = extra
            seconds[n, r, which] = seconds.get((n, r, which), 0.0) + spent
    main_scores = table(METHODS, results, DATA, 0.7, "whole days")
    reference = by_store(best_fixed(whole, 0.7), whole)
    days = sum(len(s["demand"]) - WARMUP for s in whole)

    print("\n=== cost, % of mean demand, r = 0.7, whole days ===")
    print(f"{'':<24}{'cost':>7}{'missed':>8}{'left':>7}{'order changed':>15}   by how much demand moved, least to most     ms/day")
    print(f"{'best fixed, hindsight':<24}{np.mean(list(reference.values())):7.2f}")
    for n in sorted(main_scores, key=lambda n: np.mean(list(main_scores[n].values()))):
        x = np.mean(more[n, 0.7, "whole days"], 0)
        print(f"{n:<24}{np.mean(list(main_scores[n].values())):7.2f}{x[0]:8.1f}{x[1]:7.1f}{x[2]:14.0%}    " + "".join(f"{v:9.1f}" for v in x[3:]) + f"{1000 * seconds[n, 0.7, 'whole days'] / days:12.3f}")

    get = main_scores.__getitem__
    rows = [line("H1, H2 floored - linucb", get("floored"), get("linucb")),
            *(line(f"H4 regression - {b}", get("regression"), get(b)) for b in ("linucb", "quantile free", "step free"))]
    p4 = max(row[-1] for row in rows[1:])  # H4 needs all three
    adjusted = holm_adjust([rows[0][-1], p4])
    print("\n=== hypotheses: difference in % of the second's cost [95% bootstrap]; Holm over H1 and H4 ===")
    show(rows, [adjusted[0]] + [adjusted[1]] * 3)
    _, m, low, high, *_ = rows[0]
    print("H1:", "supported" + ("" if m <= -5 else ", but under 5%") if high < 0 and adjusted[0] < 0.05 else "not supported", "| H2:", "supported" if high < 5 else "not supported",
          "| H4:", "supported" if all(row[3] < 0 for row in rows[1:]) and adjusted[1] < 0.05 else "not supported")
    print("\n=== floored against each other method, not adjusted ===")
    show([line(f"floored - {b}", get("floored"), get(b)) for b in main_scores if b != "floored"])
    print("\n=== robustness of floored - linucb and of regression - linucb ===")
    city = {s["store"]: s["city"] for s in whole}
    for a in ("floored", "regression"):
        gap = {c: np.mean([get(a)[s] - get("linucb")[s] for s in city if city[s] == c]) for c in sorted(set(city.values()))}
        base = np.mean(list(get("linucb").values())) / 100
        out = [np.mean([get(a)[s] - get("linucb")[s] for s in city if city[s] != c]) / base for c in gap]
        by_city = {k: {c: float(np.mean([get(k)[s] for s in city if city[s] == c])) for c in gap} for k in (a, "linucb")}
        show([line(f"{a} - linucb, cities as units ({len(gap)})", by_city[a], by_city["linucb"])])
        print(f"   leaving out any one city: {min(out):+.1f} to {max(out):+.1f}%")
        for r, which in ((0.5, "whole days"), (0.9, "whole days"), (0.7, "all days, estimated")):
            t = table(MAIN, results, DATA, r, which)
            show([line(f"{a} - linucb, r = {r}, {which}", t[a], t["linucb"])])
    print("\n=== all days, sold-out ones estimated, r = 0.7 ===")
    t = table(MAIN, results, DATA, 0.7, "all days, estimated")
    print({n: round(float(np.mean(list(v.values()))), 2) for n, v in sorted(t.items(), key=lambda kv: np.mean(list(kv[1].values())))})
    print("\n=== one product per store: with context, and floored under other guesses (this uses the test data) ===")
    t = table((*METHODS, *(f"floored, {g}" for g in OTHER_GUESSES)), results, DATA, 0.7, "one per store")
    print({n: round(float(np.mean(list(v.values()))), 2) for n, v in sorted(t.items(), key=lambda kv: np.mean(list(kv[1].values())))})
    show([line("manager in context - linucb in context", t["manager in context"], t["linucb in context"]),
          line("manager in context - floored", t["manager in context"], t["floored"])])
    if len(sys.argv) < 3:
        out = {"cities": city, **{f"{n} | {r} | {w}": by_store(np.array(v), DATA[w]) for (n, r, w), v in results.items()}}
        Path(__file__).with_name("output").joinpath("stores.json").write_text(json.dumps(out, default=float).replace("}, ", "},\n"))


if __name__ == "__main__":
    main()
