"""How much could a perfect chooser between methods have won, per store or group? Saved scores only; nothing is rerun.

A ceiling, chosen in hindsight on data already used: it can rule a selection layer out, never support one.
Run: python docs/milestone12/audit/selection_ceiling.py
"""
import json
from pathlib import Path
from statistics import mean

E = Path(__file__).resolve().parents[3] / "experiments"


def report(name: str, table: dict[str, list[float]]) -> None:
    best = min(table, key=lambda k: mean(table[k]))
    perfect = mean(map(min, *table.values()))
    print(f"\n{name}: {len(table[best])} units")
    for k, v in sorted(table.items(), key=lambda kv: mean(kv[1])):
        print(f"   {k:<24}{mean(v):8.3f}   best in {sum(x == min(y) for x, y in zip(v, zip(*table.values()))):3d}")
    print(f"   perfect choice per unit {perfect:8.3f}   {100 * (perfect / mean(table[best]) - 1):+.1f}% against always {best}")


def main() -> None:
    s = json.loads(next(E.glob("exp48_*")).joinpath("output/stores.json").read_text())
    end = " | 0.7 | whole days"
    food = {k[:-len(end)]: v for k, v in s.items() if k.endswith(end)}
    food = {k: [v[i] for i in sorted(v)] for k, v in food.items() if isinstance(v, dict)}
    one_product = {k: v for k, v in food.items() if not k.startswith("regression") and "free" not in k}
    report("experiment 48, same information, r = 0.7", one_product)
    pair = {k: food[k] for k in ("linucb", "fixed from warm-up")}
    report("experiment 48, adapt or not", pair)
    a = json.loads(next(E.glob("exp46_*")).joinpath("output/units_atlas.json").read_text())
    n = len(a["units"])
    report("RIPE Atlas groups, our manager or the long-memory LinUCB", {k: a[k] for k in ("floored", "optimism 0.999 0.5") if len(a[k]) == n})
    lines = next(E.glob("exp44_*")).joinpath("output/results.txt").read_text().splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("group pair"))
    names = [x.strip().replace(" ", "_") for x in lines[start].split("  ") if x.strip()][2:]
    rows = []
    for x in lines[start + 1:]:
        cells = x.split()
        try:
            values = [float(c.strip("%")) for c in cells[-len(names):]]
        except ValueError:
            break
        if len(values) < len(names):
            break
        rows.append((cells[0], values))
    groups = sorted({g for g, _ in rows})
    print(f"\nread {len(rows)} pairs in {len(groups)} groups from experiment 44")
    col = {k: [v[names.index(k)] for _, v in rows] for k in ("floored", "early_favourite")}
    report("RIPE Atlas pairs, adapt or keep the early favourite", col)


if __name__ == "__main__":
    main()
