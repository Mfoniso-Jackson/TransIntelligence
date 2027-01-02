"""Plays the past week by week: at each of 13 dates, four weeks apart over the last year, forecast the next seven days, then look."""
from __future__ import annotations

from multiprocessing import get_context

import numpy as np

from experiments.forecast_check.methods import HORIZON

ORIGINS, APART = 13, 28


def one_shop(job):
    shop, methods = job
    last = shop["day"][-1] + 1
    rows = {m: [] for m in methods}
    actual = []
    for k in range(ORIGINS, 0, -1):
        start = last - k * APART + (APART - HORIZON)
        before, ahead = shop["day"] < start, (shop["day"] >= start) & (shop["day"] < start + HORIZON) & shop["complete"]
        past = {n: v[before & shop["complete"]] for n, v in shop.items()}
        ahead = {n: v[ahead] for n, v in shop.items()}
        if not len(ahead["day"]) or len(past["day"]) < 60:
            continue
        actual.append(ahead["sold"])
        for m, f in methods.items():
            rows[m].append(f(past, {n: v for n, v in ahead.items() if n in ("day", "price", "holiday")}))
    return int(shop["store"][0]), np.concatenate(actual), {m: np.concatenate(r) for m, r in rows.items()}


JOBS: list = []


def _run(i):
    return one_shop(JOBS[i])


def play(shops, methods, workers=4):
    JOBS[:] = [(s, methods) for s in shops]
    with get_context("fork").Pool(workers) as pool:
        return pool.map(_run, range(len(JOBS)), chunksize=2)


def error(actual, forecast) -> float:
    """Units wrong, as % of units sold."""
    return 100 * np.abs(actual - forecast).sum() / actual.sum()


def table(results) -> dict[str, np.ndarray]:
    return {m: np.array([error(a, f[m]) for _, a, f in results]) for m in results[0][2]}
