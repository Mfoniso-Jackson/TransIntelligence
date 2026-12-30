"""How many stores does the next experiment need? Screening stores only; ratio 0.7; the unit is the store.

Run: python experiments/real_data_screening/fresh_retail_power.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys
from collections import defaultdict

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402

from fresh_retail import START, cost, series  # noqa: E402

R = 0.7


def smoothed(d, share):
    """A quantile tracked step by step (stochastic approximation); a stand-in for an adaptive rival."""
    q, out = np.quantile(d[:START], R), []
    for x in d[START:]:
        out.append(cost(q, x, R))
        q += share * (R - (x < q))
    return np.mean(out)


def main() -> None:
    every = series(sys.argv[1])
    stores, hours = defaultdict(list), np.concatenate([s[4] for s in every])
    print("hours out of stock per day (6-22h), share of days: " + ", ".join(f"{a}-{b}: {np.mean((hours >= a) & (hours <= b)):.0%}" for a, b in ((0, 0), (1, 3), (4, 8), (9, 16))))
    for store, _, _, sale, out, _ in every:
        d = sale[out == 0]
        if len(d) < 200 or d.mean() <= 0:
            continue
        d = d / d.mean()
        row = [np.mean([cost(np.quantile(d[max(0, t - w):t], R), d[t], R) for t in range(START, len(d))]) for w in (7, 14, 28)]
        stores[store].append(row + [smoothed(d, s) for s in (0.05, 0.1, 0.2)])
    names = ("last 7", "last 14", "last 28", "step .05", "step .1", "step .2")
    table = np.array([np.mean(v, 0) for v in stores.values()])
    print(f"{len(table)} stores; mean cost", dict(zip(names, np.round(100 * table.mean(0), 1))))
    base = table[:, 0]
    for i, name in enumerate(names[1:], 1):
        d = 100 * (table[:, i] - base) / base.mean()
        print(f"{name:<9} - last 7: {d.mean():+.1f}% of its cost, sd between stores {d.std(ddof=1):.1f}; stores for 90% power at a 5% (3%) difference, alpha .01: "
              f"{int(np.ceil((3.857 * d.std(ddof=1) / 5) ** 2))} ({int(np.ceil((3.857 * d.std(ddof=1) / 3) ** 2))})")


if __name__ == "__main__":
    main()
