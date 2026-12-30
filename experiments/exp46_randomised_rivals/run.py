"""Experiment 46: do rivals that explore at random take away the lead?

Every linear rival so far explored by optimism. In the simulations of Werge et al. (2026), randomised versions had far less regret.
Two are run here (rivals.py): `own` (Thompson sampling) and `shared` (one draw a step for all actions). Each has the settings that
were best on development data of the same kind (calibration.py), chosen separately for each arena. Ours keeps one configuration, `floored`.

Arenas
- domains, with a state: the generated kinds of change, sixty new seeds (1800 to 1859). A fresh test.
- routes42, routes43, atlas: all used before, so these can weaken earlier conclusions, not make new ones.

H1. `floored` is better than each randomised rival in both simulated arenas.
H2. On routes43 and on the atlas, where a lead over LinUCB is claimed, `floored` is better than each randomised rival.
Expected: both hold, since in development the randomised versions were no better than optimism in three arenas of four.
On routes42 no lead over LinUCB was claimed for the manager of that time; it is shown for completeness.

Decision. Where H2 fails, the paper's claim for that arena is narrowed to rivals that explore by optimism. A randomised rival
significantly better than ours anywhere is reported first. Then, unfair to ours: the best of twenty settings of each style, chosen on the test data.
Not covered: choosing language models (experiments 39 to 41).

Regret: % of random play in simulation, % of the best latency on networks. Units, intervals and Holm's correction as in experiment 45.

Run: PYTHONPATH=. python experiments/exp46_randomised_rivals/run.py ARENA [DIRECTORY]
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import WARMUP, Player, play
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp42_authors_code.worlds import CHANGING, stateless
from experiments.exp43_never_locked_out.run import PLAYERS
from experiments.exp45_dal_as_stated import run as r45
from experiments.exp46_randomised_rivals.rivals import GRID, player

SEEDS, STEPS = range(1800, 1860), 5000
TUNED = {
    "domains": ("optimism 0.98 0.5", "own 0.99 0.5", "shared 0.98 0.25"),
    "with a state": ("optimism 0.98 0.25", "own 0.99 0.25", "shared 0.99 0.25"),
    "routes42": ("optimism 0.998 2.0", "own 0.995 0.5", "shared 0.995 2.0"),
    "routes43": ("optimism 0.998 2.0", "own 0.995 0.5", "shared 0.995 2.0"),
    "atlas": ("optimism 0.999 0.5", "own 0.995 1.0", "shared 0.995 2.0"),
}


def _job(job) -> float:
    name, where = job
    who = PLAYERS[name] if name == "floored" else player(*GRID[name])
    if isinstance(where[1], str) and SIMULATED:
        seed, kind = where
        n, scale = STEPS, 0.01

        def here():
            return kind if ARENA == "with a state" else stateless(kind, STEPS, seed)
        return play(who, here(), seed, n)["regret"] / play(Player(), here(), seed, n)["regret"] / scale
    here, seed, n, scale = r45.PLACES[where]
    return play(who, here, seed, n)["regret"] / (n - WARMUP) / scale


def main() -> None:
    global ARENA, SIMULATED
    ARENA = sys.argv[1]
    SIMULATED = ARENA in ("domains", "with a state")
    if SIMULATED:
        kinds = CHANGING if ARENA == "domains" else [k for k in KINDS + LATER_KINDS if k != "still"]
        places = [(s, k) for s in SEEDS for k in kinds]
    else:
        r45.fill(ARENA, sys.argv[2])
        places = list(r45.PLACES)
    jobs = [(c, w) for c in ("floored", *GRID) for w in places]
    with get_context("fork").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    units = sorted({u for u, _ in places})

    def score(c: str) -> list[float]:
        return [mean(out[c, w] for w in places if w[0] == u) for u in units]

    print(f"=== {ARENA}: {len(places)} runs, {len(units)} units; regret in % of {'random play' if SIMULATED else 'the best latency'} ===")
    for c in sorted(("floored", *GRID), key=lambda c: mean(score(c))):
        print(f"  {c:<24}{mean(score(c)):.3f}{'   tuned in development' if c in TUNED[ARENA] else ''}")
    _, own, shared = TUNED[ARENA]
    print("tuned in development (Holm over the first two)")
    print_family([compare(f"floored - {c}", score("floored"), score(c)) for c in (own, shared)])
    print("others (Holm over these lines)")
    best = {s: min((g for g in GRID if g.startswith(s)), key=lambda c: mean(score(c))) for s in ("optimism", "own", "shared")}
    print_family([compare(f"floored - {TUNED[ARENA][0]}", score("floored"), score(TUNED[ARENA][0]))]
                 + [compare(f"floored - {c} (best in hindsight)", score("floored"), score(c)) for c in best.values()]
                 + [compare(f"{own} - {TUNED[ARENA][0]}", score(own), score(TUNED[ARENA][0])), compare(f"{shared} - {TUNED[ARENA][0]}", score(shared), score(TUNED[ARENA][0]))])


if __name__ == "__main__":
    main()
