"""Experiment 32 -- experiment 29 again, on a governor that is quick
enough to use what a self-model tells it (docs/phase9-self-model.md)

Experiment 29 found no use for a self-model: even an agent told the exact
error of each of its answers did worse, because the governor was slow to
turn a retry into a better answer. `PerActionGovernor` (experiment 30)
removed that obstacle. This is the same test with only the governor
changed: same worlds, same policies, same settings.

Hypotheses, fixed before running on the evaluation seeds, on regret
averaged over the four patterns of long life, in both environments:

H1. `learned` beats the governor alone.
H2. `learned` beats `recheck`, one retry of every action per revision.
H3. `learned` beats `fixed`, the same self-model without a record.
H4. `true_errors`, the bound with perfect self-knowledge, beats `recheck`:
    self-knowledge is now worth having.
H5. Over the 12 earlier scenarios (1600 trials) `learned` and `fixed` are
    not materially worse than the governor alone (upper 95% limit of the
    difference under 10%).

A self-model is adopted, meaning recommended for use with this governor,
if it beats both the governor alone and `recheck` in both environments and
meets H5 in both. If both self-models qualify, the simpler `fixed` is the
one adopted unless H3 holds in at least one environment.

The calibration seeds (1000-1002 long, 1000-1007 short) point towards H1,
H2 and H4, and are unclear on H3. No setting was changed after seeing
them. Evaluation: seeds 900-923 (long) and 900-929 (short).

Run: PYTHONPATH=. python experiments/exp32_self_model_per_action/run.py
"""
from __future__ import annotations

from multiprocessing import get_context
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import (
    GAMMAS, N_TRIALS as SHORT_TRIALS, print_comparisons, print_regret, run_all,
)
from experiments.exp28_self_model.run import ALL_SCENARIOS, register
from experiments.exp29_long_lived_self_model.run import ACTIONS, INVESTIGATORS, PATTERNS, simulate
from experiments.exp30_per_action_governor.run import per_action
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import PerActionConfig, PerActionGovernor

LONG_SEEDS, SEEDS = tuple(range(900, 924)), tuple(range(900, 930))
MARGIN = 0.10
CONDITIONS = tuple(INVESTIGATORS)  # governor, recheck, fixed, learned, true_errors
SHORT = ("governor", "recheck", "fixed", "learned")


class _Reporting(PerActionGovernor):
    """Tells its investigator about revisions, as experiment 29's loop
    does and experiment 21's does not."""

    investigator = None

    def observe(self, transition):
        update = super().observe(transition)
        if update.changed and self.investigator is not None:
            self.investigator.revised(self, ACTIONS, transition.time)
        return update


def short_condition(name: str):
    def make(form, schedule):
        models = _Reporting(form, PerActionConfig(evidence=10.0))
        models.investigator = INVESTIGATORS[name](None)
        if hasattr(models.investigator, "total_steps"):
            models.investigator.total_steps = SHORT_TRIALS
        return models
    return make


def _long(job) -> dict[str, float]:
    condition, pattern, environment, seed = job
    return simulate(condition, pattern, environment, seed, make=per_action(learn_moves=False))


def run_long(conditions=CONDITIONS, seeds=LONG_SEEDS, processes: int = 4) -> dict:
    jobs = [(c, p, e, s) for s in seeds for p in PATTERNS for e in GAMMAS for c in conditions]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_long, jobs, chunksize=1)))


def main() -> None:
    out = run_long()

    def values(c, p, e, metric="regret"):
        if p == "mean":
            return [mean(v) for v in zip(*(values(c, q, e, metric) for q in PATTERNS))]
        return [out[c, p, e, s][metric] for s in LONG_SEEDS]

    print("=== long lives: regret [95% CI]; first half; retries; revisions ===")
    for e in GAMMAS:
        for p in (*PATTERNS, "mean"):
            for c in CONDITIONS:
                v = values(c, p, e)
                low, high = mean_confidence_interval(v)
                print(f"{e:<11}{p:<10}{c:<13}{mean(v):>6.0f} {f'[{low:.0f}, {high:.0f}]':<15}"
                      + "".join(f"{mean(values(c, p, e, m)):>6.0f}" for m in ("first_half", "retries", "revisions")))

    print("\n=== H1-H4: paired differences in regret (Holm over all lines) ===")
    pairs = (("learned", "governor"), ("learned", "recheck"), ("learned", "fixed"), ("fixed", "governor"),
             ("fixed", "recheck"), ("true_errors", "recheck"), ("true_errors", "learned"), ("recheck", "governor"))
    keys = [(a, b, e, p) for a, b in pairs for e in GAMMAS for p in ("mean", *PATTERNS)]
    tests = [compare_paired(values(a, p, e), values(b, p, e)) for a, b, e, p in keys]
    for (a, b, e, p), t, adjusted in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{a:<12}- {b:<9}{e:<11}{p:<10}{t.mean_difference:>7.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<16}"
              f"{t.mean_difference / mean(values(b, p, e)):>7.1%}  p={adjusted:.4f}")

    register()
    short = run_all({c: short_condition(c) for c in SHORT}, ALL_SCENARIOS, seeds=SEEDS)
    print("\n=== the earlier scenarios ===")
    print_regret(short, SHORT, ALL_SCENARIOS, GAMMAS)
    print("\n=== H5: mean regret over the scenarios, against the governor alone ===")
    for e in GAMMAS:
        means = {c: [mean(r["regret"] for r in seed) for seed in zip(*(short[c, s, e] for s in ALL_SCENARIOS))] for c in SHORT}
        base = mean(means["governor"])
        for c in SHORT[1:]:
            t = compare_paired(means[c], means["governor"])
            print(f"{e:<11}{c:<9}{mean(means[c]):.0f} vs {base:.0f}: {t.mean_difference / base:.1%}, "
                  f"[{t.low / base:.1%}, {t.high / base:.1%}]   {'within' if t.high < MARGIN * base else 'NOT SHOWN'}")
    for c in ("learned", "fixed"):
        print_comparisons(short, c, ("governor", "recheck"), ALL_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
