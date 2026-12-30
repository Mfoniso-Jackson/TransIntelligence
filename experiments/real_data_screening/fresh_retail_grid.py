"""How should the choices be laid out? Screening stores only, ratio 0.7, complete days: orders on a fixed grid around the warm-up mean, against free quantities.

Run: python experiments/real_data_screening/fresh_retail_grid.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402

from fresh_retail import START, cost, series  # noqa: E402

R, WINDOW = 0.7, 7


def main() -> None:
    rows, outside = [], []
    grids = [(n, low, high) for n in (8, 12, 16) for low, high in ((0.4, 2.5), (0.25, 4.0), (0.1, 6.0))]
    for _, _, _, sale, out, _ in series(sys.argv[1]):
        d = sale[out == 0]
        if len(d) < 200 or d[:START].mean() <= 0:
            continue
        d = d / d[:START].mean()
        q = np.array([np.quantile(d[t - WINDOW:t], R) for t in range(START, len(d))])
        x = d[START:]
        best = np.quantile(x, R)
        row = [np.mean(cost(q, x, R)), np.mean(cost(best, x, R))]
        for n, low, high in grids:
            g = np.geomspace(low, high, n)
            row.append(np.mean(cost(g[abs(np.log(np.maximum(q, 1e-9))[:, None] - np.log(g)).argmin(1)], x, R)))
        rows.append(np.array(row) / x.mean())
        outside.append([np.mean((q < low) | (q > high)) for low, high in ((0.4, 2.5), (0.25, 4.0), (0.1, 6.0))])
    m = 100 * np.mean(rows, 0)
    print(f"{len(rows)} series; last 7 days, any quantity: {m[0]:.1f}% of mean demand; best fixed quantity: {m[1]:.1f}")
    for (n, low, high), v in zip(grids, m[2:]):
        print(f"{n:>2} orders from {low} to {high} times the warm-up mean: {v:.1f} ({100 * (v / m[0] - 1):+.1f}%)")
    print("share of days on which the wanted order lies outside the range:", dict(zip(("0.4-2.5", "0.25-4", "0.1-6"), np.round(np.mean(outside, 0), 3))))


if __name__ == "__main__":
    main()
