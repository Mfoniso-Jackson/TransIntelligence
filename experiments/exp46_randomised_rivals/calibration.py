"""Experiment 46: settings of the rivals, on development data only. One table per arena; the lowest mean is taken for each style.

Domains and domains with a state: generated, development seeds. Routes: simulated (experiment 43). Atlas: the twelve screened anchors.

Run: PYTHONPATH=. python experiments/exp46_randomised_rivals/calibration.py ATLAS_DIRECTORY
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import WARMUP, Player, play
from experiments.exp42_authors_code.worlds import CHANGING, stateless
from experiments.exp43_never_locked_out.worlds import simulated_routes
from experiments.exp44_ripe_atlas.data import load, references
from experiments.exp46_randomised_rivals.rivals import GRID, STYLES, player

SEEDS = range(1000, 1010)
ATLAS: dict = {}


def _place(world):
    arena, kind, seed = world
    if arena == "domains":
        return stateless(kind, 5000, seed), seed, 5000
    if arena == "with a state":
        return kind, seed, 5000
    if arena == "routes":
        return simulated_routes(seed, 20000, kind), str(seed), 20000
    return ATLAS[kind], kind, ATLAS[kind].domain.n_steps


def _world(world) -> dict[str, float]:
    """Every setting in one world, relative to random play (atlas: to the best latency)."""
    where, seed, n = _place(world)
    out = {}
    for name, setting in GRID.items():
        out[name] = play(player(*setting), where, seed, n)["regret"]
        where, seed, n = _place(world)
    base = play(Player(), where, seed, n)["regret"] if world[0] != "atlas" else references(where, WARMUP)["level"] * (n - WARMUP)
    return {k: 100 * v / base for k, v in out.items()}


def main() -> None:
    ATLAS.update(load(sys.argv[1], 0, 12, 1743465600, 90, all_pairs=True))
    arenas = {
        "domains": [("domains", k, s) for k in CHANGING for s in SEEDS],
        "with a state": [("with a state", k, s) for k in KINDS + LATER_KINDS if k != "still" for s in SEEDS],
        "routes": [("routes", early, s) for early in (False, True) for s in SEEDS],
        "atlas": [("atlas", k, 0) for k in list(ATLAS)[::4]],
    }
    worlds = [w for ws in arenas.values() for w in ws]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(worlds, pool.map(_world, worlds, chunksize=1)))
    print("mean regret, % of random play (atlas: of the best latency)\n" + " " * 22 + "".join(a.rjust(14) for a in arenas))
    means = {(a, g): mean(out[w][g] for w in ws) for a, ws in arenas.items() for g in GRID}
    for g in GRID:
        print(g.ljust(22) + "".join(f"{means[a, g]:14.3f}" for a in arenas))
    print("\nchosen")
    for a in arenas:
        print(a.ljust(14), {s: min((g for g in GRID if g.startswith(s)), key=lambda g: means[a, g]) for s in STYLES})


if __name__ == "__main__":
    main()
