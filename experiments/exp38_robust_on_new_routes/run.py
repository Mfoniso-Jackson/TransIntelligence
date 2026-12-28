"""Experiment 38 -- does it hold on to stale answers for less long, and is
that enough on real routes it has not seen?

Experiment 37: on real links the recommended manager had 49% more regret
than the best simple rival, mostly from staying with a link that was no
longer best. Simulation (calibration.py) points to two causes.

- Long-tailed noise. A few very slow replies inflate the manager's idea of
  ordinary noise, and real changes then look small. `outlier_limit` caps
  what one outcome can teach.
- Short sight. A retry was valued for its next 20 choices only. Here a
  better route stays better for hours, thousands of choices.

`robust` has both changes. Test data: routes between four regions, direct or
by relay, and links between Singapore's zones (data.py). The design was
committed when only the first ten days had been looked at (screening.py); the
test is on the rest.

LinUCB was tuned again, on the same development data and by the same rule as
`robust`. That gave the setting already called `linucb_away`. `linucb_long`
is the setting that did best on the Virginia links alone.

Regret is in percent of the best route's latency, averaged over the six
pairs of regions, per block of five days. "Not worse": the upper 95% limit
of the difference is under 10% of the rival's regret.

H1. routes: `robust` is not worse than *each* of `linucb_away`,
    `linucb_long` and `window_linucb`. This is the hypothesis that decides.
H2. routes: it is better than `doubting`, the manager as it was.
H3. generated domains, new seeds: it is not worse than `doubting`.
    In calibration it was about 11% worse there, so this may well fail.
H4. Singapore's zones, where little changes: its regret is not above
    `doubting`'s by 1% of latency.

Decision.
- H1 holds: `robust` is recommended for choices like these. It becomes the
  default everywhere only if H3 holds too.
- H1 does not hold, even if merely inconclusive: discounted LinUCB is
  recommended for one-step choices without a state, being far simpler.
- Differences under 1% of latency are called small whatever their p-value.

Run: PYTHONPATH=. python experiments/exp38_robust_on_new_routes/run.py REGIONS_DIR
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp34_expecting_drift.players import Player, discounted, drifting, play, windowed
from experiments.exp34_expecting_drift.run import LINUCB_AWAY, USEFUL_FOR, WINDOW, compare, print_family
from experiments.exp35_doubting_unchecked_answers.run import LEAST_DOUBT
from experiments.exp37_real_data.rivals import MovingAverage
from experiments.exp37_real_data.run import MOVING_AVERAGE, hindsight
from experiments.exp38_robust_on_new_routes.data import PAIRS, load
from transintelligence.evaluation import compare_paired

# From calibration.py.
OUTLIER_LIMIT, LONG_SIGHT, LINUCB_LONG = 3.0, 60, (0.998, 1.0)
DOMAIN_SEEDS, DOMAIN_STEPS = range(1400, 1440), 4000

PLAYERS = {
    "robust": drifting(LONG_SIGHT, least_doubt=LEAST_DOUBT, outlier_limit=OUTLIER_LIMIT),
    "capped only": drifting(USEFUL_FOR, least_doubt=LEAST_DOUBT, outlier_limit=OUTLIER_LIMIT),
    "long sight only": drifting(LONG_SIGHT, least_doubt=LEAST_DOUBT),
    "doubting": drifting(USEFUL_FOR, least_doubt=LEAST_DOUBT),
    "linucb_away": discounted(*LINUCB_AWAY),
    "linucb_long": discounted(*LINUCB_LONG),
    "window_linucb": windowed(*WINDOW),
    "moving_average": Player(bandit=lambda actions: MovingAverage(actions, *MOVING_AVERAGE)),
    "random": Player(),
}
ON_DOMAINS = ("robust", "doubting", "linucb_away", "linucb_long", "random")
CHANGING = tuple(k for k in KINDS + LATER_KINDS if k != "still")
PLACES: dict = {}  # (name, block) -> Away; filled before the workers are forked


def _job(job) -> tuple[float, float]:
    """Mean regret per step, and share of retries."""
    name, where, seed = job
    here = PLACES.get(where, where)
    n = DOMAIN_STEPS if isinstance(here, str) else here.domain.n_steps
    result = play(PLAYERS[name], here, str(where) if seed is None else seed, n)
    return result["regret"] / (n - 100), result["retries"] / n


def main() -> None:
    names = []
    for name, shortlist, blocks in load(sys.argv[1]):
        names.append(name)
        PLACES.update({(name, b): here for b, here in blocks.items()})
        print(f"{name}: {', '.join(shortlist)}; {len(blocks)} blocks")
    pairs, zones = [f"{a}-{b}" for a, b in PAIRS], [n for n in names if n.startswith("zone")]
    jobs = [(c, w, None) for w in PLACES for c in PLAYERS]
    jobs += [(c, k, s) for k in (*CHANGING, "still") for s in DOMAIN_SEEDS for c in ON_DOMAINS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.map(hindsight, PLACES.values(), chunksize=1)))
    shown = (*PLAYERS, "best_single", "last_hours_best")

    def share(c: str, where) -> float:
        """Regret in percent of the best route's latency."""
        regret = seen[where][c] if c in seen[where] else out[c, where, None][0]
        return 100 * regret / seen[where]["level"]

    blocks = sorted({b for _, b in PLACES})

    def per_block(c: str, places) -> list[float]:
        found = ([share(c, (p, b)) for p in places if (p, b) in PLACES] for b in blocks)
        return [mean(v) for v in found if v]

    for title, places in (("routes between regions", pairs), ("zones of Singapore", zones)):
        print(f"\n=== {title}: regret in % of the best one's latency (share of retries) ===")
        print(" " * 17 + "".join(p.rjust(20) for p in places) + "mean".rjust(9) + "worst block".rjust(13))
        for c in shown:
            retries = f"  ({mean(out[c, w, None][1] for w in PLACES if w[0] in places):.2%})" if c in PLAYERS else ""
            print(c.ljust(17) + "".join(f"{mean(per_block(c, [p])):20.3f}" for p in places)
                  + f"{mean(per_block(c, places)):9.3f}{max(per_block(c, places)):13.3f}" + retries)
    print("best one's latency, us:", {p: round(mean(seen[w]["level"] for w in PLACES if w[0] == p)) for p in names})

    def on_domains(c: str, kinds) -> list[float]:
        return [mean(out[c, k, s][0] / out["random", k, s][0] for k in kinds) for s in DOMAIN_SEEDS]

    print("\n=== generated domains: share of random play's regret ===")
    for k in (*CHANGING, "still"):
        print(k.ljust(18) + "".join(f"{c:>15}{mean(on_domains(c, (k,))):7.1%}" for c in ON_DOMAINS[:-1]))
    print("mean of ten".ljust(18) + "".join(f"{c:>15}{mean(on_domains(c, CHANGING)):7.1%}" for c in ON_DOMAINS[:-1]))

    def against(label: str, rival: str, places, ours: str = "robust"):
        return compare(f"{label}: {ours} - {rival}", per_block(ours, places), per_block(rival, places))

    rows = [against("H1 routes", c, pairs) for c in ("linucb_away", "linucb_long", "window_linucb")]
    rows += [against("H2 routes", "doubting", pairs),
             compare("H3 domains: robust - doubting", on_domains("robust", CHANGING), on_domains("doubting", CHANGING))]
    rows += [against("routes", c, pairs) for c in ("capped only", "long sight only", "moving_average")]
    rows += [against("zones", c, zones) for c in ("linucb_away", "linucb_long", "doubting")]
    rows += [compare("domains: robust - linucb_away", on_domains("robust", CHANGING), on_domains("linucb_away", CHANGING)),
             compare("still: robust - doubting", on_domains("robust", ("still",)), on_domains("doubting", ("still",)))]
    print("\n=== comparisons (Holm over all lines) ===")
    print_family(rows)
    t = compare_paired(per_block("robust", zones), per_block("doubting", zones))
    print(f"\nH4 zones: robust - doubting {t.mean_difference:+.3f} [{t.low:+.3f}, {t.high:+.3f}] % of latency")


if __name__ == "__main__":
    main()
