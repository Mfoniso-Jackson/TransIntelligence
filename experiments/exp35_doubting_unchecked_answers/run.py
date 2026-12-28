"""Experiment 35 -- doubting answers that have not been checked
(docs/phase10-transfer.md)

Experiment 34's `DriftingModelManager` narrowly missed its milestone. Its
write-up blamed the quick reaction to an action's own recent errors. Single
runs on development seeds say otherwise: the bad ones are those where the
method concluded, from the action it was using, that nothing changes, and
stopped checking the others.

`least_doubt` is the fix: an unchecked answer is always assumed to go stale
at some minimum rate. It changes uncertainty only, never an answer.

(The blueprint gave the number 35 to the assembled agent. That and what
follows it move up by one.)

Hypotheses, fixed before evaluation. "Not worse" means that the upper 95%
limit of the difference is under 10%. Regret in generated domains is taken
as a share of random play's in the same domain, so that no single domain
drawn dominates. That differs from experiment 34, which judged each kind
on raw regret; raw means are printed too.

There are ten kinds of changing domain. The six of experiment 34 have been
seen, though not on these seeds. The four in `LATER_KINDS` are new: only
reference players had been run in them when this was written.

H1. `doubting` is not worse than `linucb` in every one of the ten kinds.
H2. It is significantly better than `linucb` in at least one.
H3. It is better than `drift_probe`, experiment 34's version, on average
    over the ten.
H4. At home it is not worse than `self_model`, the present system, over
    long lives and over the 12 earlier scenarios, in both environments.
H5. Control: where nothing changes it is not worse than `drift_probe`.

Milestone, as in the blueprint: H1 and H2.

Recommendation: `doubting` replaces the present system as the recommended
manager if H4 holds, it is not worse than `linucb` on average over the ten
kinds and over the four new ones, and it is significantly worse in none.
This is a weaker requirement than the milestone, and than experiment 34's
rule, which had no place for a method that beats the present system
everywhere but falls short of the milestone.

Seeds 1200-1319 in the generated domains, 1200-1215 for long lives and
1200-1229 for the earlier scenarios.

Run: PYTHONPATH=. python experiments/exp35_doubting_unchecked_answers/run.py
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from environments.domains.generated import KINDS, LATER_KINDS
from experiments.exp21_adaptive_model_revision.run import GAMMAS, N_TRIALS as SHORT_TRIALS, print_regret, run_all
from experiments.exp28_self_model.run import ALL_SCENARIOS, register
from experiments.exp29_long_lived_self_model.run import PATTERNS, utility
from experiments.exp32_self_model_per_action.run import short_condition
from experiments.exp34_expecting_drift.players import HOME, SELF_MODEL, Player, discounted, drifting, play
from experiments.exp34_expecting_drift.run import LINUCB, LINUCB_AWAY, USEFUL_FOR, compare, print_family
from transintelligence.evaluation import mean_confidence_interval
from transintelligence.meta_intelligence import (
    DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers,
)

LEAST_DOUBT = 3e-3  # see calibration.py
AWAY_TRIALS, HOME_TRIALS = 5000, 8000
AWAY_SEEDS, HOME_SEEDS, SHORT_SEEDS = tuple(range(1200, 1320)), tuple(range(1200, 1216)), tuple(range(1200, 1230))
SEEN = tuple(k for k in KINDS if k != "still")
CHANGING = SEEN + LATER_KINDS

PLAYERS = {
    "doubting": drifting(USEFUL_FOR, least_doubt=LEAST_DOUBT),
    "drift_probe": drifting(USEFUL_FOR),
    "linucb": discounted(*LINUCB),
    "linucb_away": discounted(*LINUCB_AWAY),
    "self_model": SELF_MODEL,
    "random": Player(),
}
AWAY = ("doubting", "drift_probe", "linucb", "linucb_away", "random")
AT_HOME = ("doubting", "drift_probe", "self_model", "linucb")


class _Short(DriftingModelManager):
    """With what experiment 21's loop expects to find."""

    rows_fitted = 0

    def __init__(self, form) -> None:
        super().__init__(form, DriftConfig(least_doubt=LEAST_DOUBT))
        self.investigator = SelfModelInvestigator(ShortLivedAnswers(USEFUL_FOR), utility, SHORT_TRIALS)


def _job(job) -> dict[str, float]:
    name, where, seed, n_trials = job
    return play(PLAYERS[name], where, seed, n_trials)


def run_places(names, places, seeds, n_trials: int, processes: int = 4) -> dict:
    jobs = [(c, w, s, n_trials) for s in seeds for w in places for c in names]
    with get_context("fork").Pool(processes) as pool:
        return {job[:3]: r for job, r in zip(jobs, pool.map(_job, jobs, chunksize=1))}


def main() -> None:
    out = run_places(AWAY, (*CHANGING, "still"), AWAY_SEEDS, AWAY_TRIALS)

    def share(c: str, kinds) -> list[float]:
        return [mean(out[c, k, s]["regret"] / out["random", k, s]["regret"] for k in kinds) for s in AWAY_SEEDS]

    print("=== generated domains: mean regret; share of random play's [95% CI]; worst seed's share; retries ===")
    for k in (*CHANGING, "still"):
        for c in AWAY[:-1]:
            v = share(c, (k,))
            low, high = mean_confidence_interval(v)
            print(f"{k:<18}{c:<13}{mean(out[c, k, s]['regret'] for s in AWAY_SEEDS):>6.0f}{mean(v):>8.1%} [{low:.1%}, {high:.1%}]"
                  f"{max(v):>8.1%}{mean(out[c, k, s]['retries'] for s in AWAY_SEEDS):>6.0f}")
    groups = {"mean of ten": CHANGING, "mean of the six seen": SEEN, "mean of the four new": LATER_KINDS}
    print()
    for g, kinds in groups.items():
        print(f"{g:<22}" + "".join(f"{c:>14}{mean(share(c, kinds)):>7.1%}" for c in AWAY[:-1]))

    def against(rival: str, label: str, kinds, prefix: str = ""):
        return compare(f"{prefix}doubting - {rival}, {label}", share("doubting", kinds), share(rival, kinds))

    print("\n=== comparisons on shares (Holm over all lines) ===")
    rows = [against("linucb", k, (k,), "H1 ") for k in CHANGING]
    rows += [against("linucb", g, kinds) for g, kinds in groups.items()]
    rows += [against("drift_probe", "mean of ten", CHANGING, "H3 "), against("drift_probe", "still", ("still",), "H5 "),
             against("linucb", "still", ("still",))]
    rows += [against("linucb_away", g, kinds) for g, kinds in groups.items()]
    print_family(rows)
    sys.stdout.flush()

    home = run_places(AT_HOME, HOME, HOME_SEEDS, HOME_TRIALS)

    def long(c: str, e: str) -> list[float]:
        return [mean(home[c, f"home/{p}/{e}", s]["regret"] for p in PATTERNS) for s in HOME_SEEDS]

    print("\n=== at home, long lives: regret ===")
    for e in GAMMAS:
        for p in PATTERNS:
            print(f"{e:<11}{p:<10}" + "".join(f"{c:>14}{mean(home[c, f'home/{p}/{e}', s]['regret'] for s in HOME_SEEDS):>6.0f}" for c in AT_HOME))
        print(f"{e:<11}{'mean':<10}" + "".join(f"{c:>14}{mean(long(c, e)):>6.0f}" for c in AT_HOME))
    sys.stdout.flush()

    register()
    names = ("self_model", "doubting")
    short = run_all({"self_model": short_condition("learned"), "doubting": lambda form, schedule: _Short(form)},
                    ALL_SCENARIOS, seeds=SHORT_SEEDS)
    print("\n=== at home, the 12 earlier scenarios ===")
    print_regret(short, names, ALL_SCENARIOS, GAMMAS)

    def brief(c: str, e: str) -> list[float]:
        return [mean(r["regret"] for r in seed) for seed in zip(*(short[c, s, e] for s in ALL_SCENARIOS))]

    print("\n=== H4 (Holm over all lines) ===")
    print_family([compare(f"H4 doubting - self_model, {label}, {e}", f("doubting", e), f("self_model", e))
                  for label, f in (("long lives", long), ("earlier scenarios", brief)) for e in GAMMAS]
                 + [compare(f"doubting - drift_probe, long lives, {e}", long("doubting", e), long("drift_probe", e)) for e in GAMMAS])


if __name__ == "__main__":
    main()
