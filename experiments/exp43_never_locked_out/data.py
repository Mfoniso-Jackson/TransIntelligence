"""Fresh routes: between four of the seven CALM regions not used as ends in experiments 38 and 42.

Drawn at random (seed 43) before any of their files was fetched. Same provider and dates as before, and some
links were read in the other direction then.
"""
from __future__ import annotations

from pathlib import Path

from experiments.exp38_robust_on_new_routes.data import read, routes, split

ENDS = ("Ireland", "Mumbai", "NVirginia", "Oregon")
PAIRS = tuple((a, b) for i, a in enumerate(ENDS) for b in ENDS[i + 1:])


def load(directory: str | Path):
    """Yields (name, shortlist, blocks) for each pair, as experiment 38's `load`."""
    found = {(e, p.stem.split("_to_")[1]): read(p) for e in ENDS for p in sorted(Path(directory).glob(f"{e}_to_*.10s"))}
    start = min(min(v) for v in found.values())
    for a, b in PAIRS:
        yield (f"{a}-{b}", *split(routes(found, a, b), start))
