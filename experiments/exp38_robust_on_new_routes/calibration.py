"""Experiment 38: settings, for the method and its rival alike.

Development data, all of it seen before:
- simulated links, with and without a long tail (worlds.py);
- the generated domains of experiments 34 and 35, development seeds;
- the Virginia links of experiment 37, now used up as a test.

Both methods are tuned on all three by the same rule: the lowest mean
logarithm of regret, the three groups counting equally. The Virginia zones
share a unit and are averaged as they are. (An earlier version averaged their
logarithms, which rewarded near-zero regret in one calm zone above all else;
it was replaced before any setting was chosen.)

Run: PYTHONPATH=. python experiments/exp38_robust_on_new_routes/calibration.py VIRGINIA_DIR
"""
from __future__ import annotations

import math
import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import Away, discounted, drifting, play
from experiments.exp37_real_data.data import Recorded, link_blocks, read_links
from experiments.exp38_robust_on_new_routes.worlds import simulated_links

SEEDS, SIM_STEPS, DOMAIN_STEPS, SLICE = range(1000, 1004), 8000, 4000, 8000
OURS = {f"ours cap {cap or '-'} useful {u}": drifting(u, least_doubt=3e-3, outlier_limit=cap)
        for cap in (None, 3.0, 2.0) for u in (20, 60, 200)}
RIVALS = {f"linucb {d} {b}": discounted(d, b) for d in (0.98, 0.99, 0.995, 0.998) for b in (0.25, 0.5, 1.0)}
PLAYERS = {**OURS, **RIVALS}
PLACES: dict = {}


def slices(links_dir: str) -> dict:
    """The first 8000 steps of two blocks per zone."""
    out = {}
    for (zone, block), here in link_blocks(read_links(links_dir)).items():
        if block in (3, 11):
            d = here.domain
            out["virginia", zone, block] = Away(Recorded({a: d.outcomes[a][:SLICE] for a in d.actions}, {a: d.levels[a][:SLICE] for a in d.actions}, d.sign))
    return out


def _job(job) -> float:
    player, where = job
    group, kind, seed = where
    if group == "domains":
        return play(PLAYERS[player], kind, seed, DOMAIN_STEPS)["regret"]
    here = PLACES[where] if where in PLACES else simulated_links(seed, SIM_STEPS, *kind)
    return play(PLAYERS[player], here, str(where), here.domain.n_steps)["regret"]


def main() -> None:
    PLACES.update(slices(sys.argv[1]))
    where = [("simulated", (tail, every), s) for tail in (False, True) for every in (1500, 8000) for s in SEEDS]
    where += [("domains", k, s) for k in KINDS + LATER_KINDS for s in SEEDS] + list(PLACES)
    jobs = [(p, w) for p in PLAYERS for w in where]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=2)))
    groups = {"sim, short tail": [w for w in where if w[0] == "simulated" and not w[1][0]],
              "sim, long tail": [w for w in where if w[0] == "simulated" and w[1][0]],
              "domains": [w for w in where if w[0] == "domains" and w[1] != "still"],
              "still": [w for w in where if w[1] == "still"], "virginia": list(PLACES)}
    print(" " * 26 + "".join(g.rjust(17) for g in groups) + "    score")

    def cell(p: str, ws) -> float:
        by_kind: dict = {}
        for w in ws:
            by_kind.setdefault("virginia" if w[0] == "virginia" else w[1], []).append(out[p, w])
        return mean(math.log(mean(v)) for v in by_kind.values())

    for p in PLAYERS:
        by_group = [cell(p, [w for w in where if w[0] == g]) for g in ("simulated", "domains", "virginia")]
        print(p.ljust(26) + "".join(f"{math.exp(cell(p, ws)):17.2f}" for ws in groups.values()) + f"{mean(by_group):9.3f}")


if __name__ == "__main__":
    main()
