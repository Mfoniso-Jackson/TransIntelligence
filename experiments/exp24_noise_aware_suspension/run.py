"""Experiment 24 -- can the governor stop suspending a good model during
a burst of noise, without losing what suspension gains after a real
change? (docs/adaptive-model-governance.md)

Experiment 21 found that suspension helps after severe change and causes
the governor's whole loss in noise bursts. It fires on the size of the
errors alone. The new rule also requires that each action's errors lean
to one side (`consistent_error_p_value`), as they do when an action's
effect has changed and do not when the noise is merely louder.

Hypotheses, fixed before running on the evaluation seeds:

H1. In noise bursts the new rule gives lower regret than the old one.
H2. After real change it is not materially worse: the upper end of the
    95% interval of the difference is below 10% of the old rule's regret.
H3. After abrupt severe change it still beats never suspending.

`suspend_alpha` = 0.05 was chosen on seeds 1000-1011 (`calibration.py`).
Evaluation uses seeds 100-119, not experiment 21's 0-19, because the
problem was found on those.

Run: PYTHONPATH=. python experiments/exp24_noise_aware_suspension/run.py
"""
from __future__ import annotations

from environments.transworld import RegimeSchedule
from experiments.exp21_adaptive_model_revision.run import (
    CHANGE, CONDITIONS as EXP21_CONDITIONS, GAMMAS, SCENARIOS, average, governor, print_comparisons, print_regret,
    print_secondary, run_all,
)
from transintelligence.evaluation import compare_paired

SEEDS = tuple(range(100, 120))
ALPHA = 0.05
MARGIN = 0.10


def _burst(length: int, factor: float):
    return lambda t: factor if CHANGE <= t < CHANGE + length else 1.0


NEW_SCENARIOS = {
    "long_burst": (RegimeSchedule("long_burst", lambda t: 1.0, noise_multiplier=_burst(150, 6.0)), {}),
    "loud_burst": (RegimeSchedule("loud_burst", lambda t: 1.0, noise_multiplier=_burst(40, 12.0)), {}),
    # The hard case: a sign flip hidden inside a burst.
    "change_in_burst": (RegimeSchedule("change_in_burst", lambda t: 1.0 if t < CHANGE else -1.0, (CHANGE,),
                                       _burst(40, 6.0)), {}),
}
BURSTS = ("noise_burst", "long_burst", "loud_burst")
CHANGES = ("abrupt_severe", "gradual_severe", "recurring", "delayed_feedback", "sparse_feedback", "change_in_burst")
CONDITIONS = {
    "consistent": lambda form, schedule: governor(form, suspend_alpha=ALPHA),
    "magnitude": lambda form, schedule: governor(form, suspend_alpha=None),  # experiment 21's governor
    "never_suspends": lambda form, schedule: governor(form, suspend_mean_z2=None),
    "C_cusum_recalibrated": EXP21_CONDITIONS["C_cusum_recalibrated"],
}


def register_scenarios() -> None:
    SCENARIOS.update(NEW_SCENARIOS)


def main() -> None:
    register_scenarios()
    scenarios = ("stationary", *BURSTS, *CHANGES)
    results = run_all(CONDITIONS, scenarios, seeds=SEEDS)
    print_regret(results, CONDITIONS, scenarios, GAMMAS)
    print_comparisons(results, "consistent", list(CONDITIONS)[1:], scenarios, GAMMAS)
    print(f"\n=== H2: is the new rule within {MARGIN:.0%} of the old one after real change? ===")
    for e in GAMMAS:
        for s in CHANGES:
            new, old = ([r["regret"] for r in results[c, s, e]] for c in ("consistent", "magnitude"))
            t, base = compare_paired(new, old), average(results["magnitude", s, e], "regret")
            print(f"{e:<11}{s:<18}difference {t.mean_difference / base:>7.1%}   upper limit {t.high / base:>7.1%}   "
                  f"{'within' if t.high < MARGIN * base else 'NOT SHOWN'}")
    print_secondary(results, CONDITIONS, scenarios, GAMMAS)


if __name__ == "__main__":
    main()
