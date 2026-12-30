"""Runs for experiment 44: from one RIPE Atlas anchor to another, direct or through a third of the same group.

As in experiments 38 to 43: a route through a third place is the sum of the two pings of the same time slot; six routes are shortlisted by their
median over the first ten days; learners see logarithms and are scored on each hour's median. Different here: a step is 240 seconds, not 10, and
each pair is one run of all the remaining days instead of blocks of five.
"""
from __future__ import annotations

import json
import math
from array import array
from pathlib import Path
from statistics import mean, median

from experiments.exp34_expecting_drift.players import Away
from experiments.exp37_real_data.data import Recorded
from experiments.exp44_ripe_atlas.fetch import ANCHORS

INTERVAL, HOUR, HEAD, N_OPTIONS, FEWEST = 240, 15, 10 * 360, 6, 4


def read(folder: Path, first: int, last: int, start: int, n: int) -> dict[tuple[int, int], list]:
    pings: dict[tuple[int, int], list] = {}
    for path in folder.glob(f"pings_{first}_{last}_{start}_*.json"):
        target = int(path.stem.split("_")[-2])
        for source, time, rtt in json.loads(path.read_text()):
            if source != target:
                pings.setdefault((source, target), [None] * n)[(time - start) // INTERVAL] = rtt
    return pings


def routes(pings: dict[tuple[int, int], list], a: int, b: int) -> dict[str, list]:
    found = {"direct": pings[a, b]} if (a, b) in pings else {}
    for r in sorted({x for pair in pings for x in pair} - {a, b}):
        if (a, r) in pings and (r, b) in pings:
            found[f"via {r}"] = [None if x is None or y is None else x + y for x, y in zip(pings[a, r], pings[r, b])]
    return found


def run_for(found: dict[str, list]) -> Away | None:
    """None if under four routes are usable, or half of the steps after the first ten days."""
    early = {}
    for name, series in found.items():
        seen = [v for v in series[:HEAD] if v is not None]
        if len(seen) > 0.7 * HEAD:
            early[name] = median(seen)
    names = sorted(early, key=early.get)[:N_OPTIONS]
    n = max(map(len, found.values()), default=0)
    steps = [t for t in range(HEAD, n) if all(found[o][t] is not None for o in names)]
    if len(names) < FEWEST or len(steps) < 0.5 * (n - HEAD):
        return None
    hours: dict[int, list[int]] = {}
    for t in steps:
        hours.setdefault(t // HOUR, []).append(t)
    level = {o: {h: median(found[o][t] for t in ts) for h, ts in hours.items()} for o in names}
    return Away(Recorded({o: array("d", (math.log(found[o][t]) for t in steps)) for o in names},
                         {o: array("d", (level[o][t // HOUR] for t in steps)) for o in names}, -1.0))


def load(folder: str | Path, first: int, last: int, start: int, days: int, all_pairs: bool = False) -> dict[str, Away]:
    """Pairs of neighbours in the drawn order; each anchor is an end once. `all_pairs` is for development."""
    group = [a[0] for a in json.loads(ANCHORS.read_text())[first:last]]
    pings = read(Path(folder), first, last, start, days * 86400 // INTERVAL)
    pairs = [(a, b) for i, a in enumerate(group) for b in group[i + 1:]] if all_pairs else list(zip(group[::2], group[1::2]))
    runs = {f"{a}-{b}": run_for(routes(pings, a, b)) for a, b in pairs}
    return {name: here for name, here in runs.items() if here is not None}


def references(here: Away, warmup: int) -> dict[str, float]:
    """Regret per step of three that need no learning, and the best route's level. `early_favourite` keeps the first of the shortlist;
    `last_hours_best` measures every route."""
    d, steps = here.domain, range(warmup, here.domain.n_steps)
    best = [min(d.levels[a][t] for a in d.actions) for t in steps]
    kept = {a: mean(d.levels[a][t] - b for b, t in zip(best, steps)) for a in d.actions}
    total, choice = 0.0, d.actions[0]
    for i, t in enumerate(steps):
        if t % HOUR == 0 or i == 0:
            choice = min(d.actions, key=lambda a: mean(d.outcomes[a][r] for r in range(max(0, t - HOUR), t)))
        total += d.levels[choice][t] - best[i]
    return {"early_favourite": kept[d.actions[0]], "best_single": min(kept.values()), "last_hours_best": total / len(best), "level": mean(best)}
