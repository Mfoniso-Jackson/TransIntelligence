"""Experiment 43 -- does a floor under retries cure the lock-out, and what does it cost?

Experiment 42: after a slow spell near the start, the manager never tried the best
route again in five days. In simulation it does the same (tests/test_rechecks.py). `BoundedRechecks` adds two
things to any investigator: an action that did surprisingly badly is looked at again after 30 steps, then 60, and so on;
and every action is retried once the time since its last try is long enough for its believed cost.

Settings were chosen on development simulations only (calibration.py): `floored` is the recommended manager,
`doubting`, with budget 0.0003 and first look 30, the same everywhere. Without the outlier cap of `robust` it did better on simulated routes.
On sixteen development seeds of the early spell it had 27% less regret than `doubting`, better on twelve; the six seeds
used for tuning had suggested 60%.

Test data, none of it looked at:
- routes between Ireland, Mumbai, North Virginia and Oregon, experiment 38's protocol;
- generated domains with a state, new seeds;
- simulated routes with a slow spell near the start, new seeds: the defect itself.

Regret: on routes percent of the best route's latency, averaged over six pairs per block of five days; elsewhere share of
random play's. "Not worse": the upper 95% limit of the difference is under 10% of the rival's regret.

H1. real routes: `floored` is better than `doubting`.
H2. domains: `floored` is not worse than `doubting`. (About 2% worse in development.)
H3. simulated routes with an early spell: `floored` is better than `doubting`, and than each LinUCB.
H4. real routes: `floored` is not worse than each of three LinUCB settings, among them
    (0.99, 1.0), the best in hindsight in experiment 42.

Expected: H2 and H3 hold. H1 depends on how often real routes have such spells. H4 will
probably be inconclusive: eighteen blocks were too few to tell good methods apart before.

Decision.
- H2 and H3 hold, and on real routes `floored` is not significantly worse than `doubting`: it becomes the recommended manager.
- On real routes LinUCB stays the recommendation unless `floored` is significantly better than all three.
- Any LinUCB significantly better there is reported first.

Run: PYTHONPATH=. python experiments/exp43_never_locked_out/run.py REGIONS_DIR
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import WARMUP, Player, discounted, play
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp37_real_data.run import hindsight
from experiments.exp43_never_locked_out.data import PAIRS, load
from experiments.exp43_never_locked_out.players import floored
from experiments.exp43_never_locked_out.worlds import simulated_routes

BUDGET, FIRST_LOOK = 3e-4, 30
DOUBTING, ROBUST = dict(useful_for=20, least_doubt=3e-3), dict(useful_for=60, least_doubt=3e-3, outlier_limit=3.0)
DOMAIN_SEEDS, DOMAIN_STEPS = range(1700, 1740), 4000
SIM_SEEDS, SIM_STEPS = range(1700, 1740), 12000
CHANGING = tuple(k for k in KINDS + LATER_KINDS if k != "still")
LINUCB = {"linucb 0.99": discounted(0.99, 1.0), "linucb 0.995": discounted(0.995, 1.0), "linucb 0.998": discounted(0.998, 1.0)}
PLAYERS = {
    "floored": floored(budget=BUDGET, first_look=FIRST_LOOK, **DOUBTING),
    "doubting": floored(budget=None, **DOUBTING),
    "robust": floored(budget=None, **ROBUST),
    "robust floored": floored(budget=BUDGET, first_look=FIRST_LOOK, **ROBUST),
    **LINUCB, "random": Player(),
}
PLACES: dict = {}


def _job(job) -> tuple[float, float]:
    """Mean regret per step, and share of retries."""
    name, where, seed = job
    if where in PLACES:
        here, n, seed = PLACES[where], PLACES[where].domain.n_steps, str(where)
    elif where == "spell":
        here, n = simulated_routes(seed, SIM_STEPS, True), SIM_STEPS
    else:
        here, n = where, DOMAIN_STEPS
    result = play(PLAYERS[name], here, seed, n)
    return result["regret"] / (n - WARMUP), result["retries"] / n


def main() -> None:
    for name, shortlist, blocks in load(sys.argv[1]):
        PLACES.update({(name, b): here for b, here in blocks.items()})
        print(f"{name}: {', '.join(shortlist)}; {len(blocks)} blocks", flush=True)
    pairs, blocks = [f"{a}-{b}" for a, b in PAIRS], sorted({b for _, b in PLACES})
    jobs = [(c, w, None) for w in PLACES for c in PLAYERS]
    jobs += [(c, "spell", s) for s in SIM_SEEDS for c in PLAYERS]
    in_domains = ("floored", "doubting", "robust floored", *LINUCB, "random")
    jobs += [(c, k, s) for k in (*CHANGING, "still") for s in DOMAIN_SEEDS for c in in_domains]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.map(hindsight, PLACES.values(), chunksize=1)))

    def per_block(c: str, places=pairs) -> list[float]:
        def share(w):
            return 100 * (seen[w][c] if c in seen[w] else out[c, w, None][0]) / seen[w]["level"]
        found = ([share((p, b)) for p in places if (p, b) in PLACES] for b in blocks)
        return [mean(v) for v in found if v]

    print("\n=== real routes: regret in % of the best route's latency ===\n" + " " * 17 + "".join(p.rjust(19) for p in pairs) + "     mean  worst block  worst single")
    for c in (*PLAYERS, "best_single", "last_hours_best"):
        single = max(v for p in pairs for v in per_block(c, [p]))
        tries = f"  retries {mean(out[c, w, None][1] for w in PLACES):.2%}" if c in PLAYERS else ""
        print(c.ljust(17) + "".join(f"{mean(per_block(c, [p])):19.3f}" for p in pairs) + f"{mean(per_block(c)):9.3f}{max(per_block(c)):13.3f}{single:14.3f}" + tries)
    print("best route's latency, us:", {p: round(mean(seen[w]["level"] for w in PLACES if w[0] == p)) for p in pairs})

    def shares(c: str, kinds) -> list[float]:
        return [mean(out[c, k, s][0] / out["random", k, s][0] for k in kinds) for s in DOMAIN_SEEDS]

    print("\n=== simulations: share of random play's regret ===\n" + " " * 18 + "".join(c.rjust(16) for c in in_domains[:-1]))
    for title, kinds in (*((k, (k,)) for k in (*CHANGING, "still")), ("mean of ten", CHANGING), ("early spell", ("spell",))):
        print(title.ljust(18) + "".join(f"{mean(shares(c, kinds)):16.2%}" for c in in_domains[:-1]))

    rows = [compare("H1 routes: floored - doubting", per_block("floored"), per_block("doubting")),
            compare("H2 domains: floored - doubting", shares("floored", CHANGING), shares("doubting", CHANGING))]
    rows += [compare(f"H3 early spell: floored - {c}", shares("floored", ("spell",)), shares(c, ("spell",))) for c in ("doubting", *LINUCB)]
    rows += [compare(f"H4 routes: floored - {c}", per_block("floored"), per_block(c)) for c in LINUCB]
    print("\n=== hypotheses (Holm over these lines) ===")
    print_family(rows)
    rows = [compare(f"routes: floored - {c}", per_block("floored"), per_block(c)) for c in ("robust", "robust floored", "best_single")]
    rows += [compare("routes: robust floored - robust", per_block("robust floored"), per_block("robust")),
             compare("still: floored - doubting", shares("floored", ("still",)), shares("doubting", ("still",)))]
    rows += [compare(f"domains: floored - {c}", shares("floored", CHANGING), shares(c, CHANGING)) for c in LINUCB]
    print("\n=== others (Holm over these lines) ===")
    print_family(rows)


if __name__ == "__main__":
    main()
