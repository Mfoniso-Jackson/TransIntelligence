"""H3 of experiment 48: is there anything to win by switching between memory lengths? As fresh_retail_headroom.py did on screening stores,
demand known, whole days, any quantity, r = 0.7: moving quantiles over 7 to 112 days, the best per 28 days in hindsight, against a placebo with
the signs of the daily differences flipped. H3 holds if the gain, less the placebo's, is not above zero (upper 95% limit under 1% of cost).

Run: PYTHONPATH=. python experiments/exp48_fresh_food/headroom.py HELD_OUT.npz
"""
import sys

import numpy as np

from experiments.exp48_fresh_food.data import load
from experiments.exp48_fresh_food.shop import by_store, cost
from transintelligence.evaluation import compare_paired

R, WINDOWS, START, BLOCK = 0.7, (7, 14, 28, 56, 112), 112, 28


def main() -> None:
    rng, kept, rows = np.random.default_rng(0), [], []
    for s in load(sys.argv[1]):
        d = s["demand"]
        if len(d) < START + 4 * BLOCK:
            continue
        n = (len(d) - START) // BLOCK * BLOCK
        x = d[START:START + n]
        q = np.column_stack([np.quantile(np.lib.stride_tricks.sliding_window_view(d, w)[START - w:START - w + n], R, axis=1) for w in WINDOWS])
        c = 100 * cost(x[:, None], q, R) / x.mean()
        blocks = lambda a: a.reshape(-1, BLOCK, len(WINDOWS)).mean(1).min(1).mean()  # noqa: E731
        extra = c - c[:, :1]
        kept.append(s)
        rows.append((c[:, 0].mean(), blocks(c), c[:, 0].mean() + np.mean([blocks(extra * rng.choice((-1, 1), (n, 1))) for _ in range(20)])))
    base, best, lucky = (by_store(v, kept) for v in np.array(rows).T)
    unit = np.mean(list(base.values())) / 100
    print(f"{len(rows)} series, {len(base)} stores; last 7 days {100 * unit:.2f}% of mean demand")
    for name, v in (("best memory per 28 days, hindsight", best), ("from luck alone (placebo)", lucky)):
        print(f"{name:<40}{np.mean(list(v.values())) / unit - 100:+.1f}%")
    c = compare_paired([lucky[s] for s in base], [best[s] for s in base])
    print(f"gain beyond luck {c.mean_difference / unit:+.1f}% [{c.low / unit:+.1f}, {c.high / unit:+.1f}] of cost: H3", "supported" if c.high / unit < 1 else "not supported")


if __name__ == "__main__":
    main()
