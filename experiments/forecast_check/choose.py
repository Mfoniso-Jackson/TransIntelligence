"""Chooses one setting for each kind of method, on the development shops. Run: python experiments/forecast_check/choose.py DEV.npz"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.forecast_check import methods as M  # noqa: E402
from experiments.forecast_check.data import load  # noqa: E402
from experiments.forecast_check.score import play, table  # noqa: E402

if __name__ == "__main__":
    shops, t = load(sys.argv[1]), time.time()
    scores = table(play(shops, {**M.SIMPLE, **M.SIMPLE_PRICE, **M.TOOL, **M.TOOL_PRICE}))
    print(f"{len(shops)} development shops. Units wrong as % of units sold: mean and median over shops")
    for kind in ("SIMPLE", "SIMPLE_PRICE", "TOOL", "TOOL_PRICE"):
        print(f"\n{kind}")
        for m in sorted(getattr(M, kind), key=lambda m: scores[m].mean()):
            print(f"  {m:62}{scores[m].mean():7.2f}{sorted(scores[m])[len(shops) // 2]:8.2f}")
    print(f"seconds {time.time() - t:.0f}", file=sys.stderr)
