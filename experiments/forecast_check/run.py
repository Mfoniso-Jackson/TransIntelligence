"""The test of the sample report: does a forecasting tool beat an average that fits in a spreadsheet?

Fixed in the commit before the test shops were scored:
- Measure: units wrong as % of units sold, for each shop, over 13 weeks spread over its last year, on days without a sell-out.
- Main question: the tool's best set-up on the development shops against the best simple average there (`TOOL`, `SIMPLE` below).
- Verdict. "The tool earns its place" if its error is at least 5% lower (ratio of means over shops) and the whole 95% interval is below zero.
  "Keep the average" if the whole interval is above zero. Otherwise "no clear difference: keep the cheaper one".
- Intervals: bootstrap over shops, 10,000 draws. Nothing is changed after the look.
- Side questions, reported whatever they show: the tool as installed; a second tool; the same weekday last week; the average over 28 days.
- Money: every unit wrong is priced at 0.7 when missed and 0.3 when left over, as in experiment 48. These prices are assumed.

Run: python experiments/forecast_check/run.py TEST.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.forecast_check import methods as M  # noqa: E402
from experiments.forecast_check.data import load  # noqa: E402
from experiments.forecast_check.score import play, table  # noqa: E402

SIMPLE = "average of 7 days, weekday"
TOOL = "the same, no yearly pattern"
OTHERS = ["Prophet as installed", "AutoETS", "average of 28 days", "same day last week"]
OUT = Path(__file__).parent / "output"


def compare(a: np.ndarray, b: np.ndarray, rng) -> dict:
    """How much larger a is than b, in % of b: ratio of means, with an interval over shops, and the share of shops where a is smaller."""
    draw = rng.integers(len(a), size=(10_000, len(a)))
    low, high = np.percentile(100 * (a[draw].mean(1) / b[draw].mean(1) - 1), [2.5, 97.5])
    return {"more": 100 * (a.mean() / b.mean() - 1), "low": low, "high": high, "better_in": 100 * float((a < b).mean())}


def verdict(c: dict) -> str:
    if c["more"] <= -5 and c["high"] < 0:
        return "the tool earns its place"
    return "keep the average" if c["low"] > 0 else "no clear difference: keep the cheaper one"


def main() -> None:
    shops = load(sys.argv[1])
    names = [SIMPLE, TOOL, *OTHERS]
    everything = {**M.SIMPLE, **M.TOOL, **M.TOOL_PRICE}
    results = play(shops, {n: everything[n] for n in names})
    scores, rng = table(results), np.random.default_rng(0)
    print(f"{len(shops)} test shops, {sum(len(a) for _, a, _ in results)} shop-days\n")
    print(f"{'method':62}{'units wrong, %':>15}{'sum of errors, %':>18}{'cost, %':>9}")
    summary = {}
    for n in names:
        bias = np.mean([100 * (f[n] - a).sum() / a.sum() for _, a, f in results])
        cost = np.mean([100 * np.where(a > f[n], 0.7 * (a - f[n]), 0.3 * (f[n] - a)).sum() / a.sum() for _, a, f in results])
        summary[n] = {"wrong": float(scores[n].mean()), "median": float(np.median(scores[n])), "bias": float(bias), "cost": float(cost)}
        print(f"{n:62}{scores[n].mean():15.2f}{bias:18.2f}{cost:9.2f}")
    print(f"\nagainst '{SIMPLE}': error larger by, 95% interval, share of shops where it is smaller")
    against = {n: compare(scores[n], scores[SIMPLE], rng) for n in names[1:]}
    for n, c in against.items():
        print(f"{n:62}{c['more']:+7.1f}%  [{c['low']:+.1f}, {c['high']:+.1f}]{c['better_in']:8.0f}%")
    print(f"\nVERDICT: {verdict(against[TOOL])}")
    OUT.mkdir(exist_ok=True)
    (OUT / "run.json").write_text(json.dumps({"simple": SIMPLE, "tool": TOOL, "shops": len(shops), "days": sum(len(a) for _, a, _ in results), "methods": summary,
                                              "against": against, "verdict": verdict(against[TOOL]), "per_shop": {n: scores[n].round(3).tolist() for n in names}}, indent=1))


if __name__ == "__main__":
    main()
