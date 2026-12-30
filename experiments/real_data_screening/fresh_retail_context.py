"""Does what is known on the morning of the order (price, weekday, holiday, weather) leave more to gain than memory length does?
Screening stores only, complete days. One ridge regression shared by all products, fitted on the earlier dates, judged on the later ones.

Weather is the recorded weather of the day itself, so a forecast would do a little worse; `no weather` leaves it out.

Then: could a monitor gain by switching each product, every 28 days, between that regression and the last seven days? With a placebo as in
fresh_retail_headroom.py, and a feasible version that follows the cheaper of the two over the previous 28 days.

Run: python experiments/real_data_screening/fresh_retail_context.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from fresh_retail import cost  # noqa: E402

SPLIT = np.datetime64("2024-09-01")
WEATHER = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")


def main() -> None:
    names = set(pq.read_schema(sys.argv[1]).names)
    extra = [c for c in ("holiday_flag", "activity_flag", *WEATHER) if c in names]
    t = pq.read_table(sys.argv[1], columns=["store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt", "discount", *extra])
    v = {c: np.array(t[c]) for c in t.column_names if c != "dt"}
    day = np.array(t["dt"].to_pylist(), dtype="datetime64[D]")
    order = np.lexsort((day, v["product_id"], v["store_id"]))
    v, day = {c: a[order] for c, a in v.items()}, day[order]
    cuts = np.flatnonzero(np.diff(v["store_id"]) | np.diff(v["product_id"])) + 1
    X, ratio, simple, base, when, who, which = [], [], {r: [] for r in (0.5, 0.7, 0.9)}, [], [], [], []
    for p in np.split(np.arange(len(day)), cuts):
        p = p[v["stock_hour6_22_cnt"][p] == 0]
        if len(p) < 200 or v["sale_amount"][p].mean() <= 0:
            continue
        d = v["sale_amount"][p] / v["sale_amount"][p].mean()
        raw = np.column_stack([np.log(np.clip(v["discount"][p], 0.05, 1.5)), np.eye(7)[day[p].astype(int) % 7], *(v[c][p].astype(float) for c in extra)])
        mean = lambda a: (np.cumsum(np.vstack([np.zeros(a.shape[1]), a]), 0)[7:] - np.cumsum(np.vstack([np.zeros(a.shape[1]), a]), 0)[:-7])[:-1] / 7  # noqa: E731
        level = mean(d[:, None])[:, 0] + 0.05
        X.append(raw[7:] - mean(raw))  # how today differs from the last seven days
        ratio.append(np.log((d[7:] + 0.05) / level))
        base.append((level, d[7:]))
        when.append(day[p][7:])
        which.append(np.full(len(d) - 7, len(which)))
        who.append(np.full(len(d) - 7, v["store_id"][p][0]))
        for r in simple:
            simple[r].append(np.quantile(np.lib.stride_tricks.sliding_window_view(d, 7)[:-1], r, axis=1))
    X, ratio, when, who, which = np.vstack(X), np.concatenate(ratio), np.concatenate(when), np.concatenate(who), np.concatenate(which)
    level, d = (np.concatenate(a) for a in zip(*base))
    early = when < SPLIT
    print(f"{early.sum()} days to fit, {(~early).sum()} days to judge, {len(set(who))} stores; extra columns: {extra}")
    sets = {"level of 7 days, nothing else": [], "price": [0], "weekday": list(range(1, 8)), "price and weekday": list(range(8)),
            **({"all but weather": [i for i in range(X.shape[1]) if i < 8 or extra[i - 8] not in WEATHER], "all": list(range(X.shape[1]))} if extra else {})}
    for r in simple:
        plain = cost(np.concatenate(simple[r])[~early], d[~early], r)
        print(f"ratio {r}: last 7 days {100 * plain.mean() / d[~early].mean():.2f}% of mean demand")
        for name, cols in sets.items():
            A = np.column_stack([np.ones(len(X)), X[:, cols]])
            sd = A.std(0) + (A.std(0) == 0)
            Z = A / sd
            w = np.linalg.solve(Z[early].T @ Z[early] + 10 * np.eye(Z.shape[1]), Z[early].T @ ratio[early])
            guess = Z @ w
            q = np.maximum(level * np.exp(guess + np.quantile((ratio - guess)[early], r)) - 0.05, 0)[~early]
            c = cost(q, d[~early], r)
            stores = np.array([(c - plain)[who[~early] == s].mean() / plain.mean() * 100 for s in sorted(set(who[~early]))])
            print(f"    {name:<32}{100 * c.mean() / d[~early].mean():6.2f} ({100 * (c.mean() / plain.mean() - 1):+.1f}%), better in {np.mean(stores < 0):.0%} of stores, sd between stores {stores.std(ddof=1):.1f}")
            if name == "price and weekday":
                switching(c - plain, which[~early], c.mean())


def switching(gap: np.ndarray, series: np.ndarray, regression: float) -> None:
    """gap: the regression's cost minus that of the last seven days, day by day."""
    rng, best, lucky, follow, n = np.random.default_rng(0), 0.0, 0.0, 0.0, 0
    for s in np.unique(series):
        g = gap[series == s]
        g = g[:len(g) // 28 * 28].reshape(-1, 28)
        if len(g) < 2:
            continue
        centred = (g - g.mean()) * rng.choice((-1, 1), g.shape) + g.mean()  # the product's average gap, and no better or worse months
        now = g[1:].mean(1)
        best += np.minimum(now, 0).sum() - now.sum()
        lucky += np.minimum(centred[1:].mean(1), 0).sum() - centred[1:].mean(1).sum()
        follow += np.where(g[:-1].mean(1) < 0, now, 0).sum() - now.sum()
        n += len(now)
    print(f"      switching between the two every 28 days, against the regression throughout: hindsight {100 * best / n / regression:+.1f}%, placebo {100 * lucky / n / regression:+.1f}%, "
          f"feasible {100 * follow / n / regression:+.1f}%")


if __name__ == "__main__":
    main()
