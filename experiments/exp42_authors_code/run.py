"""Experiment 42 -- does the manager hold up against published rivals, in
their authors' own code where there is any?

Until now every published method was met in our own version. Here:

- `glr`: GLR-klUCB from its author's package.
- `dal`: detection augmented learning, rebuilt from the paper (no code was
  found), its exploration and threshold scaled in development.
- `dal_printed`: the same with the settings as printed, which at these horizons
  never explore on purpose and so never restart: in effect UCB that assumes no change.

ParetoBandit's own code was compared with experiment 40's rebuild in pareto_check.py.

Two arenas, with no state to use, as these rivals expect:
- routes between Central Canada, Frankfurt, North California and Tokyo, under
  experiment 38's protocol: the first ten days choose six routes per pair, the other
  ninety are the test;
- generated domains with the state held at zero, nine kinds of change, new seeds.

Ours is the recommended setting for each arena: `robust` on routes, `doubting`
on domains, both unchanged. Each newcomer has the setting that did best in
development for that arena (calibration.py), which is more than ours gets on domains, where
`robust` did better in development.

Regret: on routes, percent of the best route's latency, averaged over six pairs per block
of five days; on domains, share of random play's. "Not worse": the upper 95%
limit of the difference is under 10% of the rival's regret.

H1. routes: `robust` is not worse than each of `glr` and `dal`.
H2. routes: nor than each of `linucb_away`, `linucb_long`, `window_linucb`. This repeats
    experiment 38's deciding hypothesis on new routes.
H3. domains: `doubting` is better than each of `glr` and `dal`.
H4. domains: it is better than `linucb_away`, the best simple rival in development.

Expected: H3 and H4 hold. H1 and H2 are uncertain: on calm links in development, a method that
assumes no change did best (`dal` for links is that method), and eighteen blocks may be too few.

Decision, for the paper and the recommendation:
- H1 and H3 hold: the draft may say that the manager holds its own against two
  published methods for changing conditions, in these two arenas.
- Any rival significantly better in an arena: that is reported first, and that
  rival is recommended there if it is the simpler one.
- H2 fails: experiment 38's result is reported as not repeated.
Differences under 1% of latency are small whatever their p-value.

Run: PYTHONPATH=. python experiments/exp42_authors_code/run.py REGIONS_DIR SMPYBANDITS PARETOBANDIT LIBRARIES
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import Player, discounted, drifting, play, windowed
from experiments.exp34_expecting_drift.run import LINUCB_AWAY, USEFUL_FOR, WINDOW, compare, print_family
from experiments.exp35_doubting_unchecked_answers.run import LEAST_DOUBT
from experiments.exp37_real_data.run import hindsight
from experiments.exp38_robust_on_new_routes.run import LINUCB_LONG, LONG_SIGHT, OUTLIER_LIMIT
from experiments.exp42_authors_code import rivals
from experiments.exp42_authors_code.data import PAIRS, load
from experiments.exp42_authors_code.worlds import CHANGING, stateless

DOMAIN_SEEDS, DOMAIN_STEPS = range(1600, 1660), 5000
OURS = {
    "robust": lambda n: drifting(LONG_SIGHT, least_doubt=LEAST_DOUBT, outlier_limit=OUTLIER_LIMIT),
    "doubting": lambda n: drifting(USEFUL_FOR, least_doubt=LEAST_DOUBT),
}
SIMPLE = {
    "linucb_away": lambda n: discounted(*LINUCB_AWAY),
    "linucb_long": lambda n: discounted(*LINUCB_LONG),
    "window_linucb": lambda n: windowed(*WINDOW),
}
ROUTES = {
    **OURS, **SIMPLE,
    "glr": lambda n: rivals.glr_bernoulli(2, 0.1, 0.01, n),
    "dal": lambda n: rivals.dal(0.4, 3.0, 0.1, n),
    "dal_printed": lambda n: rivals.dal(4.0, 1.0, 1.0, n),
    "average": lambda n: rivals.running_average(0.99),
    "random": lambda n: Player(),
}
DOMAINS = {
    **OURS, **SIMPLE,
    "glr": lambda n: rivals.glr_gauss(3.0, 0.1, n),
    "dal": lambda n: rivals.dal(0.4, 30.0, 0.03, n),
    "dal_printed": lambda n: rivals.dal(4.0, 1.0, 1.0, n),
    "average": lambda n: rivals.running_average(0.95),
    "random": lambda n: Player(),
}
PLACES: dict = {}  # (pair, block) -> Away; filled before the workers are forked


def _job(job) -> float:
    """Mean regret per step."""
    name, where, seed = job
    if where in PLACES:
        n = PLACES[where].domain.n_steps
        return play(ROUTES[name](n), PLACES[where], str(where), n)["regret"] / (n - 100)
    return play(DOMAINS[name](DOMAIN_STEPS), stateless(where, DOMAIN_STEPS, seed), seed, DOMAIN_STEPS)["regret"] / (DOMAIN_STEPS - 100)


def main() -> None:
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[2:5]))
    for name, shortlist, blocks in load(sys.argv[1]):
        PLACES.update({(name, b): here for b, here in blocks.items()})
        print(f"{name}: {', '.join(shortlist)}; {len(blocks)} blocks")
    pairs = [f"{a}-{b}" for a, b in PAIRS]
    jobs = [(c, w, None) for w in PLACES for c in ROUTES]
    jobs += [(c, k, s) for k in (*CHANGING, "still") for s in DOMAIN_SEEDS for c in DOMAINS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.map(hindsight, PLACES.values(), chunksize=1)))
    blocks = sorted({b for _, b in PLACES})

    def per_block(c: str, places=pairs) -> list[float]:
        """Regret in percent of the best route's latency."""
        def share(w):
            return 100 * (seen[w][c] if c in seen[w] else out[c, w, None]) / seen[w]["level"]
        found = ([share((p, b)) for p in places if (p, b) in PLACES] for b in blocks)
        return [mean(v) for v in found if v]

    print("\n=== routes: regret in % of the best route's latency ===")
    print(" " * 17 + "".join(p.rjust(23) for p in pairs) + "mean".rjust(9) + "worst block".rjust(13))
    for c in (*ROUTES, "best_single", "last_hours_best"):
        print(c.ljust(17) + "".join(f"{mean(per_block(c, [p])):23.3f}" for p in pairs) + f"{mean(per_block(c)):9.3f}{max(per_block(c)):13.3f}")
    print("best route's latency, us:", {p: round(mean(seen[w]["level"] for w in PLACES if w[0] == p)) for p in pairs})

    def on_domains(c: str, kinds=CHANGING) -> list[float]:
        return [mean(out[c, k, s] / out["random", k, s] for k in kinds) for s in DOMAIN_SEEDS]

    print("\n=== domains without a state: share of random play's regret ===")
    print(" " * 18 + "".join(c.rjust(15) for c in DOMAINS))
    for title, kinds in (*((k, (k,)) for k in (*CHANGING, "still")), ("mean of nine", CHANGING)):
        print(title.ljust(18) + "".join(f"{mean(on_domains(c, kinds)):15.1%}" for c in DOMAINS))

    def on(label: str, rival: str, ours: str, scores):
        return compare(f"{label}: {ours} - {rival}", scores(ours), scores(rival))

    rows = [on("H1 routes", c, "robust", per_block) for c in ("glr", "dal")]
    rows += [on("H2 routes", c, "robust", per_block) for c in SIMPLE]
    rows += [on("H3 domains", c, "doubting", on_domains) for c in ("glr", "dal")]
    rows += [on("H4 domains", "linucb_away", "doubting", on_domains)]
    print("\n=== hypotheses (Holm over these lines) ===")
    print_family(rows)
    rows = [on("routes", c, "robust", per_block) for c in ("dal_printed", "average", "doubting", "best_single")]
    rows += [on("domains", c, "doubting", on_domains) for c in ("dal_printed", "window_linucb", "average", "robust")]
    rows += [compare(f"{k}: doubting - {c}", on_domains("doubting", (k,)), on_domains(c, (k,))) for k in ("swaps", "outages", "mixed", "still") for c in ("glr", "dal")]
    print("\n=== others (Holm over these lines) ===")
    print_family(rows)


if __name__ == "__main__":
    main()
