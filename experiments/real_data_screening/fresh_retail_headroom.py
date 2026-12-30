"""Is there anything for a monitor of assumptions to gain? Screening stores only, ratio 0.7, complete days.

A monitor can at best switch, at the right moment, between rules that exist. Here: moving quantiles over 7, 14, 28, 56 and 112 days. The gain of the
best rule in hindsight is compared with a placebo in which the days are shuffled within a block across rules' cost differences (signs flipped), because
the best of several noisy rules looks good by luck. `follow` is feasible: it uses whichever rule was cheapest over the last 28 days.
Also: how often the observed share of days without a shortage departs from the 70% that the order aims at, which needs no knowledge of demand.

Run: python experiments/real_data_screening/fresh_retail_headroom.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402

from fresh_retail import cost, series  # noqa: E402

R, WINDOWS, START, BLOCK = 0.7, (7, 14, 28, 56, 112), 112, 28


def main() -> None:
    rng, rows, cover, runs = np.random.default_rng(0), [], [], []
    for _, _, _, sale, out, _ in series(sys.argv[1]):
        d = sale[out == 0]
        if len(d) < START + 4 * BLOCK or d.mean() <= 0:
            continue
        d = d / d.mean()
        q = np.array([[np.quantile(d[t - w:t], R) for w in WINDOWS] for t in range(START, len(d))])
        x = d[START:]
        c = cost(q, x[:, None], R)
        n = len(c) // BLOCK * BLOCK
        c, met = c[:n], (x[:n, None] <= q[:n])
        blocks = c.reshape(-1, BLOCK, len(WINDOWS)).mean(1)
        extra = c - c[:, :1]
        flipped = extra * rng.choice((-1, 1), (n, 1))  # no rule is truly better, same spread
        lucky = flipped.reshape(-1, BLOCK, len(WINDOWS)).mean(1).min(1).mean()
        past = np.cumsum(np.vstack([np.zeros(len(WINDOWS)), c]), 0)
        follow = np.mean([c[t, (past[t] - past[max(0, t - BLOCK)]).argmin()] for t in range(n)])
        rows.append((c[:, 0].mean(), c.mean(0).min(), blocks.min(1).mean(), c[:, 0].mean() + lucky, follow, c.mean()))
        for k, w in enumerate(WINDOWS):
            share = met[:, k].reshape(-1, BLOCK).mean(1)
            cover.append((w, met[:, k].mean(), np.mean(abs(share - R) > 2.58 * np.sqrt(R * (1 - R) / BLOCK))))
    m = 100 * np.mean(rows, 0)
    print(f"{len(rows)} series with at least {START + 4 * BLOCK} complete days; cost in % of mean demand")
    for name, v in zip(("last 7 days throughout", "best rule per series, hindsight", "best rule per 28 days, hindsight", "the same from luck alone (placebo)", "follow the cheapest of the last 28 days",
                        "average of the five rules' costs"), m):
        print(f"{name:<42}{v:6.2f} ({100 * (v / m[0] - 1):+.1f}%)")
    print("share of days without a shortage (aim 70%), and share of 28-day blocks far from it (1% expected if the assumptions held):")
    for w in WINDOWS:
        part = np.array([(a, b) for v, a, b in cover if v == w]).mean(0)
        print(f"  last {w:<4} {part[0]:.1%}  {part[1]:.1%}")


if __name__ == "__main__":
    main()
