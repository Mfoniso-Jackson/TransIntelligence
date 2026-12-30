"""Screens a fetched group of anchors: does the best route between two of them change, and is following it worth anything?

A route is direct, or through a third anchor of the group: the sum of the two pings, as nothing is really forwarded. Six routes per pair are picked by
their median over the first ten days, the rest of the time is judged. Hours with under eight complete readings are left out.

Run: python experiments/exp44_ripe_atlas/screening.py DIRECTORY FIRST LAST START_UNIX DAYS
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median

INTERVAL, HOUR, HEAD_DAYS, KEPT = 240, 15, 10, 6
PINGS: dict[tuple[int, int], list] = {}


def read(folder: Path, first: int, last: int, start: int, n: int) -> None:
    for path in folder.glob(f"pings_{first}_{last}_{start}_*.json"):
        target = int(path.stem.split("_")[-2])
        for source, time, rtt in json.loads(path.read_text()):
            if source != target:
                PINGS.setdefault((source, target), [None] * n)[(time - start) // INTERVAL] = rtt


def routes(a: int, b: int) -> dict[str, list]:
    found = {"direct": PINGS[a, b]} if (a, b) in PINGS else {}
    for r in sorted({x for pair in PINGS for x in pair} - {a, b}):
        if (a, r) in PINGS and (r, b) in PINGS:
            found[str(r)] = [None if x is None or y is None else x + y for x, y in zip(PINGS[a, r], PINGS[r, b])]
    return found


def screen(pair: tuple[int, int]) -> dict | None:
    found, head = routes(*pair), HEAD_DAYS * 86400 // INTERVAL
    early = {}
    for name, series in found.items():
        seen = [v for v in series[:head] if v is not None]
        if len(seen) > 0.7 * head:
            early[name] = median(seen)
    names = sorted(early, key=early.get)[:KEPT]
    n = len(next(iter(found.values()), ()))
    steps = [t for t in range(head, n) if all(found[o][t] is not None for o in names)]
    if len(names) < 4 or len(steps) < 0.5 * (n - head):
        return None
    hours = defaultdict(list)
    for t in steps:
        hours[t // HOUR].append(t)
    best = {h: min(names, key=lambda o: median(found[o][t] for t in ts)) for h, ts in hours.items() if len(ts) >= 8}
    judged = [t for h in best if h - 1 in best for t in hours[h]]

    def cost(route) -> float:
        return mean(found[route(t)][t] for t in judged)

    single = min(names, key=lambda o: cost(lambda t: o))
    level = cost(lambda t: single)
    leaders = Counter(best.values()).most_common(3)
    days = defaultdict(Counter)
    for h, o in best.items():
        days[h // 24][o] += 1
    return {"level": level, "leaders": [(o, k / len(best)) for o, k in leaders], "random": mean(cost(lambda t: o) for o in names),
            "early": cost(lambda t: names[0]), "last": cost(lambda t: best[t // HOUR - 1]), "each": cost(lambda t: best[t // HOUR]),
            "other": sum(d.most_common(1)[0][0] != single for d in days.values()), "days": len(days)}


def main() -> None:
    folder, (first, last, start, days) = Path(sys.argv[1]), map(int, sys.argv[2:6])
    read(folder, first, last, start, days * 86400 // INTERVAL)
    pairs = list(combinations(sorted({x for pair in PINGS for x in pair}), 2))
    with get_context("fork").Pool(4) as pool:
        rows = {p: r for p, r in zip(pairs, pool.map(screen, pairs, chunksize=1)) if r}
    print("pair, best single route in ms, then as a change from it: random, early favourite, last hour's best, each hour's best;"
          "\ndays led by another route; share of hours led by the leading routes")
    for (a, b), r in rows.items():
        parts = "".join(f"{r[k] / r['level'] - 1:9.2%}" for k in ("random", "early", "last", "each"))
        print(f"{a}-{b}{r['level']:9.2f}{parts}{r['other']:5}/{r['days']}  " + ", ".join(f"{o} {s:.0%}" for o, s in r["leaders"]))
    print(f"\n{len(rows)} of {len(pairs)} pairs complete enough")
    for k, title in (("early", "early favourite"), ("last", "last hour's best"), ("each", "each hour's best")):
        print(f"{title}: {mean(r[k] / r['level'] - 1 for r in rows.values()):+.2%} on average")
    print("pairs in which the leading route leads under 90% of hours:", sum(r["leaders"][0][1] < 0.9 for r in rows.values()))


if __name__ == "__main__":
    main()
