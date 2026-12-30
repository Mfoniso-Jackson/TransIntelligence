"""Experiment 46, a check after review: in `run.py` a randomised rival replays one sequence of draws in every world, so its results could hinge on that
sequence. Here every world has its own draws, and each rival is the mean of five replicates. The settings are those tuned beforehand and those best in hindsight.

The score of every unit goes to output/units_ARENA.json, for docs/milestone11/experiment46-independent-audit.md.

Run: PYTHONPATH=. python experiments/exp46_randomised_rivals/replicates.py ARENA [DIRECTORY]
"""
import json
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
from experiments.exp46_randomised_rivals.run import SEEDS, STEPS, TUNED

HINDSIGHT = {"domains": ("own 0.98 0.25", "shared 0.98 0.5"), "with a state": ("own 0.99 0.25", "shared 0.99 0.5"), "routes42": ("own 0.998 2.0", "shared 0.998 2.0"),
             "routes43": ("own 0.995 1.0", "shared 0.999 2.0"), "atlas": ("own 0.998 0.5", "shared 0.999 1.0")}
REPLICATES = range(5)


def _job(job) -> float:
    name, replicate, where = job
    who = PLAYERS[name] if name == "floored" else player(*GRID[name], replicate)
    if ARENA in ("domains", "with a state"):
        seed, kind = where
        base, regret = (play(p, kind if ARENA == "with a state" else stateless(kind, STEPS, seed), seed, STEPS)["regret"] for p in (Player(), who))
        return 100 * regret / base
    here, seed, n, scale = r45.PLACES[where]
    return play(who, here, seed, n)["regret"] / (n - WARMUP) / scale


def main() -> None:
    global ARENA
    ARENA = sys.argv[1]
    if ARENA in ("domains", "with a state"):
        places = [(s, k) for s in SEEDS for k in (CHANGING if ARENA == "domains" else [k for k in KINDS + LATER_KINDS if k != "still"])]
    else:
        r45.fill(ARENA, sys.argv[2])
        places = list(r45.PLACES)
    rivals = list(dict.fromkeys((*TUNED[ARENA][1:], *HINDSIGHT[ARENA])))
    optimism = TUNED[ARENA][0]
    jobs = [(c, 0, w) for c in ("floored", optimism) for w in places] + [(c, r, w) for c in rivals for r in REPLICATES for w in places]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    units = sorted({u for u, _ in places})

    def score(c: str, replicates=REPLICATES) -> list[float]:
        return [mean(out[c, r, w] for w in places if w[0] == u for r in replicates) for u in units]

    ours = score("floored", (0,))
    units_file = f"{__file__.rsplit('/', 1)[0]}/output/units_{ARENA.replace(' ', '_')}.json"
    with open(units_file, "w") as f:
        json.dump({"units": units, "floored": ours, optimism: score(optimism, (0,)), **{c: [score(c, (r,)) for r in REPLICATES] for c in rivals}}, f)
    print(f"=== {ARENA}: floored {mean(ours):.3f}; rivals, mean of {len(REPLICATES)} (each replicate) ===")
    for c in rivals:
        print(f"  {c:<18}{mean(score(c)):.3f}  (" + ", ".join(f"{mean(score(c, (r,))):.3f}" for r in REPLICATES) + ")")
    print_family([compare(f"floored - {c}{' (hindsight)' if c in HINDSIGHT[ARENA] else ''}", ours, score(c)) for c in rivals])


if __name__ == "__main__":
    main()
