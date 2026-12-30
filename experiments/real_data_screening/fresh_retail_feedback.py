"""What does it cost to see only one's own sales? Screening stores, ratio 0.7, complete days, any quantity.

After a warm-up of 28 days with demand known, a rule sees min(demand, its own order) and whether it sold out.

Run: python experiments/real_data_screening/fresh_retail_feedback.py SCREENING_PARQUET [PATH_TO_PYARROW]
"""
import sys

sys.path[:0] = sys.argv[2:3]
import numpy as np  # noqa: E402

from fresh_retail import START, cost, series  # noqa: E402

R = 0.7


def play(rule, d):
    seen, out, total = list(d[:START]), [False] * START, 0.0
    q = float(np.quantile(d[:START], R))
    for x in d[START:]:
        q = rule(seen[-7:], out[-7:], q)
        total += cost(q, x, R)
        seen.append(min(x, q))
        out.append(x > q)
    return total / (len(d) - START)


RULES = {
    "sales taken for demand": lambda s, o, q: float(np.quantile(s, R)),
    "a sold-out day counts 30% more": lambda s, o, q: float(np.quantile([v * (1.3 if c else 1) for v, c in zip(s, o)], R)),
    "a sold-out day counts 60% more": lambda s, o, q: float(np.quantile([v * (1.6 if c else 1) for v, c in zip(s, o)], R)),
    "one step up if sold out, else down": lambda s, o, q: max(q + 0.2 * np.mean(s) * (R - (not o[-1])), 0.0),
}


def main() -> None:
    rows = []
    for _, _, _, sale, out, _ in series(sys.argv[1]):
        d = sale[out == 0]
        if len(d) < 200 or d.mean() <= 0:
            continue
        d = d / d.mean()
        known = np.mean([cost(np.quantile(d[t - 7:t], R), d[t], R) for t in range(START, len(d))])
        rows.append([known, *(play(rule, d) for rule in RULES.values())])
    m = 100 * np.mean(rows, 0)
    print(f"{len(rows)} series; demand always known, last 7 days: {m[0]:.1f}% of mean demand")
    for name, v in zip(RULES, m[1:]):
        print(f"{name:<38}{v:5.1f} ({100 * (v / m[0] - 1):+.0f}%)")


if __name__ == "__main__":
    main()
