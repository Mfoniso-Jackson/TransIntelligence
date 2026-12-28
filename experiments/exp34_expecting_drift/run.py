"""Experiment 34 -- does expecting gradual change make adaptation transfer?
(docs/phase10-transfer.md)

In experiment 33 the per-action governor with its self-model lost to
discounted LinUCB in three domains out of three. The leading explanation
was that those worlds change a little all the time, while the governor
looks for sudden changes.

`DriftingModelManager` expects change instead of detecting it. It is
simpler than what docs/phase10-blueprint.md proposed, which was to add
fading to `PerActionGovernor`: early trials on development seeds showed
one mechanism doing both jobs, so there was no detector left to add to.
The blueprint's fallback arm was dropped for the same reason.

Every method has one configuration for all places, chosen by one rule on
development places (`calibration.py`). It then meets seven kinds of
generated domain that no method had been run in when this was written.
Only reference players had (random, best fixed action, best per block).
Whoever designed the domains knew the methods.

Hypotheses, fixed before evaluation. "Not worse" means that the upper 95%
limit of the difference is under 10%.

H1. `drift_probe` is not worse than `linucb` in every one of the six kinds
    that change.
H2. It is significantly better than `linucb` in at least one of them.
H3. It is significantly better than `self_model`, the present system, on
    average over those six.
H4. At home it is not worse than `self_model`, over long lives and over
    the 12 earlier scenarios, in both environments.
H5. Learning the rate is better than the best single rate (`one_rate`), on
    average over the six.
H6. Control: where nothing changes it is not worse than `no_drift`, the
    same method told that nothing ever does.

H1 and H2 together are the milestone set in the blueprint. `drift_probe`
is adopted as the recommended manager if H1 and H4 hold. If H1 holds and
H4 does not, it is recommended away from home only. Averages over kinds
are of regret as a share of random play's, so that no kind dominates.

Secondary: `linucb_away`, a harder rival whose settings were chosen for the
three away domains alone; sliding-window LinUCB, the second published one;
and the ablations `drift` (no probing) and `shared_only` (one rate for all actions).

Seeds 1100-1139 in the generated domains, 1100-1115 for long lives and
1100-1129 for the earlier scenarios.

Run: PYTHONPATH=. python experiments/exp34_expecting_drift/run.py
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import GAMMAS, N_TRIALS as SHORT_TRIALS, print_regret, run_all
from experiments.exp28_self_model.run import ALL_SCENARIOS, register
from experiments.exp29_long_lived_self_model.run import PATTERNS, utility
from experiments.exp32_self_model_per_action.run import short_condition
from experiments.exp34_expecting_drift.players import (
    HELD_OUT, HOME, NEVER_ADAPTS, PER_ACTION, RESET, SELF_MODEL, Player, discounted, drifting, play, windowed,
)
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import (
    DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers,
)

AWAY_TRIALS, HOME_TRIALS = 5000, 8000
AWAY_SEEDS, HOME_SEEDS, SHORT_SEEDS = tuple(range(1100, 1140)), tuple(range(1100, 1116)), tuple(range(1100, 1130))
MARGIN = 0.10
CHANGING = tuple(k for k in HELD_OUT if k != "still")

# From calibration.py. `LINUCB_AWAY` is the best on its three away domains alone.
LINUCB, WINDOW, USEFUL_FOR, OWN_MEMORY, ONE_RATE = (0.98, 0.25), (200, 0.5), 20, 0.7, (10, 1e-2)
LINUCB_AWAY = (0.995, 1.0)

PLAYERS: dict[str, Player] = {
    "never_adapts": NEVER_ADAPTS,
    "reset": RESET,
    "per_action": PER_ACTION,
    "self_model": SELF_MODEL,
    "linucb": discounted(*LINUCB),
    "linucb_away": discounted(*LINUCB_AWAY),
    "window_linucb": windowed(*WINDOW),
    "drift_probe": drifting(USEFUL_FOR, own_memory=OWN_MEMORY),
    "drift": drifting(None, own_memory=OWN_MEMORY),
    "shared_only": drifting(USEFUL_FOR, own_memory=0.0),
    "one_rate": drifting(ONE_RATE[0], rates=(ONE_RATE[1],)),
    "no_drift": drifting(USEFUL_FOR, rates=(0.0,)),
    "random": Player(),
}
AT_HOME = ("self_model", "linucb", "drift_probe", "drift")


class _Short(DriftingModelManager):
    """With what experiment 21's loop expects to find."""

    rows_fitted = 0

    def __init__(self, form) -> None:
        super().__init__(form, DriftConfig(own_memory=OWN_MEMORY, least_doubt=0.0))
        self.investigator = SelfModelInvestigator(ShortLivedAnswers(USEFUL_FOR), utility, SHORT_TRIALS)


def _job(job) -> dict[str, float]:
    name, where, seed, n_trials = job
    return play(PLAYERS[name], where, seed, n_trials)


def run_places(names, places, seeds, n_trials: int, processes: int = 4) -> dict:
    jobs = [(c, w, s, n_trials) for s in seeds for w in places for c in names]
    with get_context("fork").Pool(processes) as pool:
        return {job[:3]: r for job, r in zip(jobs, pool.map(_job, jobs, chunksize=1))}


def compare(label: str, ours: list[float], theirs: list[float]):
    return label, compare_paired(ours, theirs), mean(theirs)


def print_family(rows) -> None:
    """Holm-adjusted over the rows given."""
    for (label, t, base), p in zip(rows, holm_adjust([t.p_value for _, t, _ in rows])):
        verdict = ("better" if t.mean_difference < 0 else "WORSE") if p < 0.05 else "inconclusive"
        within = "not worse" if t.high < MARGIN * base else "NOT SHOWN"
        print(f"{label:<52}{t.mean_difference / base:>8.1%} [{t.low / base:>7.1%}, {t.high / base:>7.1%}]  p={p:.4f}  {verdict:<13}{within}")


def main() -> None:
    out = run_places(PLAYERS, HELD_OUT, AWAY_SEEDS, AWAY_TRIALS)

    def share(c: str, kinds=CHANGING) -> list[float]:
        return [mean(out[c, k, s]["regret"] / out["random", k, s]["regret"] for k in kinds) for s in AWAY_SEEDS]

    def regrets(c: str, k: str) -> list[float]:
        return [out[c, k, s]["regret"] for s in AWAY_SEEDS]

    print("=== generated domains: regret [95% CI]; retries; revisions; the rate believed at the end (median) ===")
    for k in HELD_OUT:
        for c in PLAYERS:
            v, (low, high) = regrets(c, k), mean_confidence_interval(regrets(c, k))
            rates = sorted(out[c, k, s].get("rate", 0.0) for s in AWAY_SEEDS)
            print(f"{k:<18}{c:<15}{mean(v):>7.0f} {f'[{low:.0f}, {high:.0f}]':<16}{mean(out[c, k, s]['retries'] for s in AWAY_SEEDS):>6.0f}"
                  f"{mean(out[c, k, s]['revisions'] for s in AWAY_SEEDS):>5.0f}" + (f"{rates[len(rates) // 2]:>9.4f}" if c.startswith(("drift", "shared")) else ""))
    print("\n=== mean over the six kinds that change, as a share of random play's regret ===")
    for c in PLAYERS:
        low, high = mean_confidence_interval(share(c))
        print(f"{c:<15}{mean(share(c)):>7.1%} [{low:.1%}, {high:.1%}]")

    print("\n=== H1-H3, H5, H6 and secondary comparisons (Holm over all lines) ===")
    rivals = ("linucb", "linucb_away", "window_linucb", "self_model", "one_rate", "shared_only", "drift", "no_drift", "reset")
    rows = [compare(f"H1 drift_probe - linucb, {k}", regrets("drift_probe", k), regrets("linucb", k)) for k in CHANGING]
    rows += [compare(f"{dict(self_model='H3 ', one_rate='H5 ').get(c, '')}drift_probe - {c}, mean of six", share("drift_probe"), share(c)) for c in rivals]
    rows += [compare("H6 drift_probe - no_drift, still", regrets("drift_probe", "still"), regrets("no_drift", "still")),
             compare("drift_probe - linucb, still", regrets("drift_probe", "still"), regrets("linucb", "still"))]
    rows += [compare(f"drift_probe - linucb_away, {k}", regrets("drift_probe", k), regrets("linucb_away", k)) for k in CHANGING]
    rows += [compare("self_model - linucb, mean of six", share("self_model"), share("linucb"))]
    print_family(rows)
    sys.stdout.flush()

    home = run_places(AT_HOME, HOME, HOME_SEEDS, HOME_TRIALS)
    print("\n=== at home, long lives: regret ===")

    def long(c: str, e: str) -> list[float]:
        return [mean(home[c, f"home/{p}/{e}", s]["regret"] for p in PATTERNS) for s in HOME_SEEDS]

    for e in GAMMAS:
        for p in PATTERNS:
            print(f"{e:<11}{p:<10}" + "".join(f"{c:>14}{mean(home[c, f'home/{p}/{e}', s]['regret'] for s in HOME_SEEDS):>6.0f}" for c in AT_HOME))
        print(f"{e:<11}{'mean':<10}" + "".join(f"{c:>14}{mean(long(c, e)):>6.0f}" for c in AT_HOME))
    sys.stdout.flush()

    register()
    names = ("self_model", "drift_probe")
    short = run_all({"self_model": short_condition("learned"), "drift_probe": lambda form, schedule: _Short(form)},
                    ALL_SCENARIOS, seeds=SHORT_SEEDS)
    print("\n=== at home, the 12 earlier scenarios ===")
    print_regret(short, names, ALL_SCENARIOS, GAMMAS)

    def brief(c: str, e: str) -> list[float]:
        return [mean(r["regret"] for r in seed) for seed in zip(*(short[c, s, e] for s in ALL_SCENARIOS))]

    print("\n=== H4 (Holm over all lines) ===")
    print_family([compare(f"H4 drift_probe - self_model, {label}, {e}", f("drift_probe", e), f("self_model", e))
                  for label, f in (("long lives", long), ("earlier scenarios", brief)) for e in GAMMAS]
                 + [compare(f"drift_probe - linucb, long lives, {e}", long("drift_probe", e), long("linucb", e)) for e in GAMMAS])


if __name__ == "__main__":
    main()
