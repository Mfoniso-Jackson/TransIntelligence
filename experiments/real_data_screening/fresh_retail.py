"""Screening FreshRetailNet-LT for milestone 11: does the best order quantity change, and is there anything to gain?

Only `screening` stores are read. The decision: how much of one product one store orders for a day; what is left is thrown away.
Demand is known on days without a stockout, and only bounded from below on the others, which are left out here (so demand is understated:
sold-out days are the busy ones). Cost: `ratio` per unit missed and 1 - `ratio` per unit left over, in units of the series' mean sale.

Rules compared, all from past complete days only: the `ratio` quantile of the last w days; the same by weekday scaling; and, with hindsight,
the best fixed quantity and the best quantity of each four weeks.

Run: python experiments/real_data_screening/fresh_retail.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

START, RATIOS, WINDOWS = 60, (0.5, 0.7, 0.9), (7, 14, 28, 56, 112, 400)


def series(path):
    t = pq.read_table(path, columns=["store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt", "discount"])
    store, product, sale, out, price = (np.array(t[c]) for c in ("store_id", "product_id", "sale_amount", "stock_hour6_22_cnt", "discount"))
    day = np.array(t["dt"].to_pylist(), dtype="datetime64[D]")
    order = np.lexsort((day, product, store))
    store, product, sale, out, price, day = (v[order] for v in (store, product, sale, out, price, day))
    cuts = np.flatnonzero(np.diff(store) | np.diff(product)) + 1
    return [(store[p[0]], product[p[0]], day[p], sale[p], out[p], price[p]) for p in np.split(np.arange(len(store)), cuts)]


def cost(q, d, ratio):
    return ratio * np.maximum(d - q, 0) + (1 - ratio) * np.maximum(q - d, 0)


def main() -> None:
    all_series = series(sys.argv[1])
    days = np.array([len(s[2]) for s in all_series])
    print(f"{len(all_series)} series in {len({s[0] for s in all_series})} stores; days {min(s[2][0] for s in all_series)} to {max(s[2][-1] for s in all_series)}; "
          f"length quartiles {np.percentile(days, (0, 25, 50, 75, 100)).astype(int)}")
    print(f"days with a stockout {np.mean(np.concatenate([s[4] > 0 for s in all_series])):.1%}; days discounted {np.mean(np.concatenate([s[5] < 0.999 for s in all_series])):.1%}; "
          f"days with no sale {np.mean(np.concatenate([s[3] == 0 for s in all_series])):.1%}")
    rows = {r: {} for r in RATIOS}
    used, stores = 0, []
    for store, _, day, sale, out, _ in all_series:
        ok = out == 0
        d, wd = sale[ok], (day[ok].astype(int) % 7)
        if len(d) < 200 or d.mean() <= 0:
            continue
        used += 1
        stores.append(store)
        d = d / d.mean()
        for r in RATIOS:
            c = {f"last {w}": [] for w in WINDOWS} | {f"weekday, last {w}": [] for w in WINDOWS[1:]}
            for t in range(START, len(d)):
                past, pw = d[:t], wd[:t]
                for w in WINDOWS:
                    c[f"last {w}"].append(cost(np.quantile(past[-w:], r), d[t], r))
                    if w > 7:
                        level = np.array([past[-w:][pw[-w:] == k].mean() if (pw[-w:] == k).any() else past[-w:].mean() for k in range(7)]) + 0.05
                        c[f"weekday, last {w}"].append(cost(level[wd[t]] * np.quantile(past[-w:] / level[pw[-w:]], r), d[t], r))
            late = d[START:]
            c["best fixed (hindsight)"] = cost(np.quantile(late, r), late, r)
            c["best per 28 days (hindsight)"] = np.concatenate([cost(np.quantile(p, r), p, r) for p in np.split(late, range(28, len(late), 28))])
            for k, v in c.items():
                rows[r].setdefault(k, []).append(np.mean(v))
    print(f"{used} series with at least 200 complete days, {len(set(stores))} stores")
    print("\nmean cost, % of mean daily sales".ljust(34) + "".join(f"ratio {r}".rjust(12) for r in RATIOS))
    for k in rows[RATIOS[0]]:
        print(k.ljust(33) + "".join(f"{100 * np.mean(rows[r][k]):12.1f}" for r in RATIOS))
    print("\nshare of series in which each window is best (ratio 0.7)")
    names = [f"last {w}" for w in WINDOWS]
    best = np.argmin([rows[0.7][n] for n in names], 0)
    print({n: f"{np.mean(best == i):.0%}" for i, n in enumerate(names)})
    fixed, moving = np.array(rows[0.7]["best fixed (hindsight)"]), np.array(rows[0.7]["best per 28 days (hindsight)"])
    print("gain of the best per 28 days over the best fixed quantity, quartiles over series:", np.round(100 * np.percentile(1 - moving / fixed, (10, 25, 50, 75, 90))), "%")
    noise = []  # the same on shuffled days: what this gain is worth when nothing changes
    rng = np.random.default_rng(0)
    for store, _, day, sale, out, _ in all_series:
        d = sale[out == 0]
        if len(d) < 200 or d.mean() <= 0:
            continue
        late = rng.permutation(d[START:])
        noise.append(1 - np.concatenate([cost(np.quantile(p, .7), p, .7) for p in np.split(late, range(28, len(late), 28))]).mean() / cost(np.quantile(late, .7), late, .7).mean())
    print("the same with the days shuffled:", np.round(100 * np.percentile(noise, (10, 25, 50, 75, 90))), "%")


if __name__ == "__main__":
    main()
