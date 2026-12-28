"""The two real datasets as places where the players of experiment 34 can
play (docs/real-data.md says where the data is and how it was screened).

In both, the outcome of *every* option at every step is known, so any
choice can be answered with what really happened.
"""
from __future__ import annotations

import csv
import math
import random
from array import array
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from typing import Sequence

from experiments.exp34_expecting_drift.players import Away

ZONES = "abcdef"
LINKS = tuple(x + "2" + y for i, x in enumerate(ZONES) for y in ZONES[i + 1:])
STEPS_PER_HOUR, STEPS_PER_BLOCK = 360, 5 * 24 * 360


class Recorded:
    """What each option gave at each step. `levels[action][trial]` is the
    typical outcome at that time, for scoring only."""

    name = "recorded"

    def __init__(self, outcomes: dict[str, Sequence[float]], levels: dict[str, Sequence[float]], sign: float) -> None:
        self.actions, self.outcomes, self.levels, self.sign = tuple(outcomes), outcomes, levels, sign
        self.n_steps = min(len(v) for v in outcomes.values())

    def state(self, trial: int) -> float:
        return 0.0  # nothing is known in advance

    def expected(self, trial: int, action: str) -> float:
        return self.levels[action][trial]

    def step(self, trial: int, action: str) -> float:
        return self.outcomes[action][trial]


def read_links(directory: str | Path) -> dict[str, dict[int, float]]:
    """First round trip, in microseconds, of each link in each 10 seconds.
    Zeros are faults of the recorder."""
    links = {}
    for link in LINKS:
        with open(Path(directory) / f"us-east-1_{link}.10s") as f:
            links[link] = {int(r[0]): float(r[2]) for r in csv.reader(f) if float(r[2]) > 0}
    return links


def link_blocks(links: dict[str, dict[int, float]]) -> dict[tuple[str, int], Away]:
    """One place per zone and five days: which other zone answers fastest?
    Players learn from the logarithm, since round trips have a long tail.
    They are scored in microseconds, on each link's median in that hour.
    Blocks with under half of their steps are left out."""
    start = min(min(v) for v in links.values())
    hourly = {}
    for link, readings in links.items():
        hours: dict[int, list[float]] = {}
        for t, v in readings.items():
            hours.setdefault((t - start) // STEPS_PER_HOUR, []).append(v)
        hourly[link] = {h: median(v) for h, v in hours.items()}
    blocks = {}
    for zone in ZONES:
        options = [link for link in LINKS if zone in link]
        steps: dict[int, list[int]] = {}
        for t in sorted(set.intersection(*(set(links[o]) for o in options))):
            steps.setdefault((t - start) // STEPS_PER_BLOCK, []).append(t)
        for block, times in steps.items():
            if len(times) >= STEPS_PER_BLOCK // 2:
                blocks[zone, block] = Away(Recorded(
                    {o: array("d", (math.log(links[o][t]) for t in times)) for o in options},
                    {o: array("d", (hourly[o][(t - start) // STEPS_PER_HOUR] for t in times)) for o in options}, -1.0))
    return blocks


def read_clicks(directory: str | Path, n_tags: int = 10) -> dict[str, list[tuple[int, int]]]:
    """(time, clicked) of the randomly shown videos, by first tag."""
    with open(Path(directory) / "video_features_basic_pure.csv") as f:
        tags = {r["video_id"]: r["tag"].split(",")[0] for r in csv.DictReader(f)}
    with open(Path(directory) / "log_random_4_22_to_5_08_pure.csv") as f:
        rows = [(int(r["time_ms"]), int(r["is_click"]), tags.get(r["video_id"], "")) for r in csv.DictReader(f)]
    common = [t for t, _ in Counter(tag for *_, tag in rows if tag).most_common(n_tags)]
    return {tag: sorted((time, click) for time, click, own in rows if own == tag) for tag in common}


def click_blocks(clicks: dict[str, list[tuple[int, int]]], n_blocks: int, seed: int = 37) -> dict[int, Away]:
    """Which topic to show? Each step offers one real showing of each tag,
    all from the same part of the period: every tag is thinned at random to
    the size of the rarest and kept in order of time. Which users got which
    video was random, so any choice is answered fairly. Scored on each
    tag's click rate over the whole period."""
    rng = random.Random(seed)
    edges = [sorted(time for v in clicks.values() for time, _ in v)[i * sum(map(len, clicks.values())) // n_blocks] for i in range(1, n_blocks)]
    parts: dict[int, dict[str, list[int]]] = {b: {} for b in range(n_blocks)}
    for tag, rows in clicks.items():
        for time, click in rows:
            parts[bisect_right(edges, time)].setdefault(tag, []).append(click)
    rate = {tag: fmean(c for _, c in rows) for tag, rows in clicks.items()}
    blocks = {}
    for b, by_tag in parts.items():
        n = min(len(v) for v in by_tag.values())
        outcomes = {tag: [v[i] for i in sorted(rng.sample(range(len(v)), n))] for tag, v in by_tag.items()}
        blocks[b] = Away(Recorded(outcomes, {tag: [rate[tag]] * n for tag in outcomes}, 1.0))
    return blocks
