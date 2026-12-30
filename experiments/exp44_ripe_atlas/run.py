"""Experiment 44 -- does the lead of experiment 43 hold on networks that are not AWS?

Test: RIPE Atlas, twenty separate groups of eight anchors at positions 12 to 171 of `anchors.json`, none looked at. Each group gives up to four
pairs of ends, and each pair one run of fifty days (July and August 2025, after ten days for the shortlist), one step per 240 seconds.
The other members of the group are the relays. Pairs without enough data are dropped by the rule in `data.py`, before anything plays.

Our method, `floored`, has experiment 43's configuration, chosen in simulation. Rivals come in two kinds.
- As they were: the three discounted LinUCBs of experiment 43.
- Tuned on the twelve screened anchors (calibration.py), the best of each family over 62 pairs: a sliding-window LinUCB (1000, 2.0),
  discounted LinUCB (0.998, 2.0) and DAL (4, 10, 0.03). They have seen this kind of data and ours has not.

Regret: percent of the best route's latency, averaged over the pairs of a group. **The group is the unit of analysis.**
"Not worse": the upper 95% limit of the difference is under 10% of the rival's regret.

H1. `floored` is better than each of the three LinUCBs as they were. This repeats experiment 43.
H2. `floored` is not worse than each of the three tuned rivals.
H3. `floored` is better than `doubting`, the manager before the repair.

Expected, from sixteen pairs of the screened anchors: H3 holds (0.90 against 1.52). H1 may be inconclusive (0.90 against 0.91, 1.53 and 1.26). H2
probably fails: the tuned window had 0.51.

Decision.
- H1 and H2 hold: the lead holds beyond AWS.
- H1 alone: it leads over rivals that were not tuned for the data, and that is all that is claimed.
- H1 fails: experiment 43 is not repeated, and the recommendation over LinUCB is withdrawn outside AWS-like data.
- Any rival significantly better than `floored` is reported first.
`robust floored` is secondary: it did better in development here and in experiment 43, but was not the configuration chosen.

Run: PYTHONPATH=. python experiments/exp44_ripe_atlas/run.py DIRECTORY
"""
from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import get_context
from statistics import mean, median

from experiments.exp34_expecting_drift.players import WARMUP, Player, discounted, play, windowed
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp42_authors_code import rivals
from experiments.exp43_never_locked_out.run import LINUCB, PLAYERS as BEFORE
from experiments.exp44_ripe_atlas.data import load, references

GROUPS = tuple((12 + 8 * g, 20 + 8 * g) for g in range(20))
START, DAYS = 1751328000, 60
TUNED = {"window tuned": lambda n: windowed(1000, 2.0), "linucb tuned": lambda n: discounted(0.998, 2.0), "dal tuned": lambda n: rivals.dal(4.0, 10.0, 0.03, n)}
OURS = ("floored", "doubting", "robust floored")
PLAY = {**{c: (lambda n, c=c: BEFORE[c]) for c in (*OURS, *LINUCB)}, **TUNED, "random": lambda n: Player()}
REFERENCES = ("early_favourite", "best_single", "last_hours_best")
PLACES: dict = {}


def _job(job) -> float:
    name, where = job
    here = PLACES[where]
    n = here.domain.n_steps
    return play(PLAY[name](n), here, where[1], n)["regret"] / (n - WARMUP)


def _load(group) -> dict:
    return load(FOLDER, *group, START, DAYS)


def main() -> None:
    global FOLDER
    FOLDER = sys.argv[1]
    with get_context("fork").Pool(4) as pool:
        for group, runs in zip(GROUPS, pool.map(_load, GROUPS, chunksize=1)):
            PLACES.update({(group[0], pair): here for pair, here in runs.items()})
    groups = sorted({g for g, _ in PLACES})
    print(f"{len(PLACES)} of {4 * len(GROUPS)} pairs usable, in {len(groups)} groups; pairs per group: {dict(Counter(Counter(g for g, _ in PLACES).values()))}", flush=True)
    jobs = [(c, w) for c in PLAY for w in PLACES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.starmap(references, [(here, WARMUP) for here in PLACES.values()])))

    def share(c: str, w) -> float:
        return 100 * (seen[w][c] if c in seen[w] else out[c, w]) / seen[w]["level"]

    def score(c: str) -> list[float]:
        return [mean(share(c, w) for w in PLACES if w[0] == g) for g in groups]

    names = (*PLAY, *REFERENCES)
    print("\n=== regret, % of the best route's latency ===\n" + " " * 18 + "    mean  median pair  worst group  worst pair")
    for c in sorted(names, key=lambda c: mean(score(c))):
        each = [share(c, w) for w in PLACES]
        print(f"{c:<18}{mean(score(c)):8.3f}{median(each):13.3f}{max(score(c)):13.3f}{max(each):12.3f}")
    print("\n=== every pair ===\ngroup pair  latency ms  " + "  ".join(names))
    for w in PLACES:
        print(w[0], w[1], f"{seen[w]['level']:.1f}", " ".join(f"{share(c, w):.3f}" for c in names))

    ours = score("floored")
    print("\n=== hypotheses (Holm over these lines) ===")
    print_family([compare(f"{h} floored - {c}", ours, score(c)) for h, cs in (("H1", LINUCB), ("H2", TUNED), ("H3", ("doubting",))) for c in cs])
    print("\n=== others (Holm over these lines) ===")
    print_family([compare(f"floored - {c}", ours, score(c)) for c in ("robust floored", "early_favourite", "best_single")]
                 + [compare(f"robust floored - {c}", score("robust floored"), score(c)) for c in (*LINUCB, *TUNED)])


if __name__ == "__main__":
    main()
