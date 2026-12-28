"""Experiment 38: a look at the first ten days only, before the design was
committed. How close are the shortlisted routes, and does the best change?

Run: PYTHONPATH=. python experiments/exp38_robust_on_new_routes/screening.py REGIONS_DIR
"""
import sys
from pathlib import Path
from statistics import median

from experiments.exp37_real_data.data import STEPS_PER_BLOCK, STEPS_PER_HOUR
from experiments.exp38_robust_on_new_routes.data import ENDS, PAIRS, SCREENING_BLOCKS, read, routes


def early(readings: dict[int, float], start: int) -> dict[int, float]:
    return {t: v for t, v in readings.items() if t < start + SCREENING_BLOCKS * STEPS_PER_BLOCK}


def show(name: str, options: dict[str, dict[int, float]], start: int) -> None:
    hours = {o: {} for o in options}
    for o, readings in options.items():
        for t, v in readings.items():
            hours[o].setdefault((t - start) // STEPS_PER_HOUR, []).append(v)
    level = {o: {h: median(v) for h, v in by.items()} for o, by in hours.items() if by}
    top = sorted(level, key=lambda o: median(level[o].values()))[:6]
    common = sorted(set.intersection(*(set(level[o]) for o in top)))
    best = [min(top, key=lambda o: level[o][h]) for h in common]
    fixed = min(sum(level[o][h] for h in common) for o in top) / len(common)
    each = sum(min(level[o][h] for o in top) for h in common) / len(common)
    print(f"{name:<20}{len(common)} hours, best changes {sum(a != b for a, b in zip(best, best[1:]))} times;"
          f" best single {fixed:.0f}, best each hour {each:.0f} us\n    "
          + ", ".join(f"{o} {median(level[o].values()):.0f} (best {best.count(o) / len(best):.0%})" for o in top))


def main() -> None:
    folder = Path(sys.argv[1])
    raw = {(e, p.stem.split("_to_")[1]): read(p) for e in ENDS for p in sorted(folder.glob(f"{e}_to_*.10s"))}
    print("first and last step of each end:", {e: (min(min(v) for k, v in raw.items() if k[0] == e), max(max(v) for k, v in raw.items() if k[0] == e)) for e in ENDS})
    start = min(min(v) for v in raw.values())
    links = {k: early(v, start) for k, v in raw.items()}
    for a, b in PAIRS:
        show(f"{a}-{b}", routes(links, a, b), start)
    zones = {n: read(folder / f"ap-southeast-1_{n}.10s") for n in ("a2b", "a2c", "b2c")}
    start = min(min(v) for v in zones.values())
    for z in "abc":
        show(f"zone {z}", {n: early(v, start) for n, v in zones.items() if z in n}, start)


if __name__ == "__main__":
    main()
