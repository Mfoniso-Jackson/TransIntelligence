"""Fresh routes: between four regions never used as ends before (docs/real-data.md).

The four were drawn at random (seed 42) from the eleven regions that were not ends in
experiment 38, before any of their files was fetched. Not wholly independent of
that experiment: same provider, same hundred days, and a relay by way of London, say,
uses a link whose other direction was read then.
"""
from __future__ import annotations

from pathlib import Path

from experiments.exp38_robust_on_new_routes.data import read, routes, split

ENDS = ("Central", "Frankfurt", "NCalifornia", "Tokyo")
PAIRS = tuple((a, b) for i, a in enumerate(ENDS) for b in ENDS[i + 1:])


def links(directory: str | Path) -> dict[tuple[str, str], dict[int, float]]:
    return {(e, p.stem.split("_to_")[1]): read(p) for e in ENDS for p in sorted(Path(directory).glob(f"{e}_to_*.10s"))}


def load(directory: str | Path):
    """Yields (name, shortlist, blocks) for each pair, as experiment 38's `load`."""
    found = links(directory)
    start = min(min(v) for v in found.values())
    for a, b in PAIRS:
        yield (f"{a}-{b}", *split(routes(found, a, b), start))
