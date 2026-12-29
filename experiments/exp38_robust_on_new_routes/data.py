"""New routes for experiment 38: AWS links between regions (docs/real-data.md).

To get from one region to another, go direct or by way of a third? The
round trip by way of R is the sum of those to R from both ends, measured in
the same ten seconds; forwarding itself is taken to cost nothing. This is
overlay routing (Andersen et al., "Resilient Overlay Networks", SOSP 2001).

The first ten days serve to shortlist the six routes with the lowest median, as
anyone would before leaving the choice to a learner. The test is on the
days after that.
"""
from __future__ import annotations

import csv
import math
from array import array
from pathlib import Path
from statistics import median

from experiments.exp34_expecting_drift.players import Away
from experiments.exp37_real_data.data import STEPS_PER_BLOCK, STEPS_PER_HOUR, Recorded

ENDS = ("London", "Ohio", "Singapore", "Saopaulo")
PAIRS = tuple((a, b) for i, a in enumerate(ENDS) for b in ENDS[i + 1:])
SCREENING_BLOCKS, N_OPTIONS = 2, 6


def read(path: Path) -> dict[int, float]:
    """First round trip in each 10 seconds, in microseconds; zeros are faults."""
    with open(path) as f:
        return {int(r[0]): float(r[2]) for r in csv.reader(f) if float(r[2]) > 0}


def routes(links: dict[tuple[str, str], dict[int, float]], a: str, b: str) -> dict[str, dict[int, float]]:
    """`links[end, other]`. Direct, and by way of every region that both ends reach."""
    relays = sorted({r for end, r in links if end == a} & {r for end, r in links if end == b})
    out = {"direct": links[a, b]}
    for r in relays:
        there, back = links[a, r], links[b, r]
        out[f"via {r}"] = {t: v + back[t] for t, v in there.items() if t in back}
    return out


def split(options: dict[str, dict[int, float]], start: int, n_options: int = N_OPTIONS) -> tuple[list[str], dict[int, Away]]:
    """The shortlist, and the blocks after screening. As in experiment 37,
    players learn from logarithms and are scored in microseconds on each
    hour's median; blocks with under half of their steps are left out."""
    first = start + SCREENING_BLOCKS * STEPS_PER_BLOCK
    early = {o: median([v for t, v in readings.items() if t < first] or [math.inf]) for o, readings in options.items()}
    chosen = sorted(early, key=early.get)[:n_options]
    hourly = {}
    for o in chosen:
        hours: dict[int, list[float]] = {}
        for t, v in options[o].items():
            hours.setdefault((t - start) // STEPS_PER_HOUR, []).append(v)
        hourly[o] = {h: median(v) for h, v in hours.items()}
    steps: dict[int, list[int]] = {}
    for t in sorted(set.intersection(*(set(options[o]) for o in chosen))):
        if t >= first:
            steps.setdefault((t - start) // STEPS_PER_BLOCK, []).append(t)
    return chosen, {block: Away(Recorded(
        {o: array("d", (math.log(options[o][t]) for t in times)) for o in chosen},
        {o: array("d", (hourly[o][(t - start) // STEPS_PER_HOUR] for t in times)) for o in chosen}, -1.0))
        for block, times in steps.items() if len(times) >= STEPS_PER_BLOCK // 2}


def load(directory: str | Path):
    """Yields (name, shortlist, blocks) for the six pairs of regions, then
    for the three zones of Singapore, whose two links need no shortlist."""
    folder = Path(directory)
    links = {(e, p.stem.split("_to_")[1]): read(p) for e in ENDS for p in sorted(folder.glob(f"{e}_to_*.10s"))}
    start = min(min(v) for v in links.values())
    for a, b in PAIRS:
        yield (f"{a}-{b}", *split(routes(links, a, b), start))
    zones = {n: read(folder / f"ap-southeast-1_{n}.10s") for n in ("a2b", "a2c", "b2c")}
    start = min(min(v) for v in zones.values())
    for z in "abc":
        yield (f"zone {z}", *split({n: v for n, v in zones.items() if z in n}, start))
