"""Experiment 26 -- does the governor still work when only one action
changes, and does its evidence test pay once revising a model costs
something? (docs/adaptive-model-governance.md)

Experiment 21 changed all actions together and made revisions free. There
the governor beat a calibrated reset only in some settings, and its
likelihood test cut false revisions without lowering regret.

Hypotheses, fixed before running on the evaluation seeds:

H1. When one action changes, the governor has lower regret than the
    calibrated reset, which forgets the five actions that did not change.
H2. If each revision costs 100, about a tenth of the reset's regret after
    a severe linear change, the governor's cost over all scenarios is
    lower than without its evidence test.

Revisions are charged afterwards: no method knows or reacts to the price.
Nothing was tuned for this experiment. Settings are those of experiments
21 and 24. Seeds 300-319, unseen so far.

Run: PYTHONPATH=. python experiments/exp26_local_and_costly_revision/run.py
"""
from __future__ import annotations

from statistics import mean

from environments.transworld import RegimeSchedule
from experiments.exp21_adaptive_model_revision.run import (
    CHANGE, CONDITIONS as EXP21_CONDITIONS, GAMMAS, SCENARIOS, governor, print_comparisons, print_regret,
    print_secondary, run_all,
)
from experiments.exp24_noise_aware_suspension.run import ALPHA
from transintelligence.evaluation import compare_paired, holm_adjust

SEEDS = tuple(range(300, 320))
PRICE = 100.0


def _flip(t: int) -> float:
    return 1.0 if t < CHANGE else -1.0


def _alternate(t: int) -> float:
    return 1.0 if (t // 400) % 2 == 0 else -1.0


LOCAL = {
    "one_large": (RegimeSchedule("one_large", _flip, (CHANGE,), affected=frozenset({"large_down"})), {}),
    "one_small": (RegimeSchedule("one_small", _flip, (CHANGE,), affected=frozenset({"small_up"})), {}),
    "one_recurring": (RegimeSchedule("one_recurring", _alternate, (400, 800, 1200),
                                     affected=frozenset({"large_down"})), {}),
}
ALL_SCENARIOS = ("stationary", "noise_burst", "abrupt_severe", "recurring", *LOCAL)
CONDITIONS = {
    "governor": lambda form, schedule: governor(form, suspend_alpha=ALPHA),
    "no_evidence_test": lambda form, schedule: governor(form, suspend_alpha=ALPHA, require_evidence=False),
    **{c: EXP21_CONDITIONS[c] for c in ("A_never_adapts", "B_sliding_200", "C_cusum_recalibrated", "D_challenger_200")},
}


def main() -> None:
    SCENARIOS.update(LOCAL)
    results = run_all(CONDITIONS, ALL_SCENARIOS, seeds=SEEDS)
    print_regret(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)
    print("\nH1: one action changes")
    print_comparisons(results, "governor", list(CONDITIONS)[1:], tuple(LOCAL), GAMMAS)

    def cost(condition: str, environment: str, price: float) -> list[float]:
        rows = zip(*(results[condition, s, environment] for s in ALL_SCENARIOS))
        return [mean(r["regret"] + price * r["revisions"] for r in seed) for seed in rows]

    print(f"\n=== H2: regret plus {PRICE:.0f} per revision, mean over all scenarios, governor minus each other ===")
    keys = [(o, e) for o in list(CONDITIONS)[1:] for e in GAMMAS]
    tests = [compare_paired(cost("governor", e, PRICE), cost(o, e, PRICE)) for o, e in keys]
    for (o, e), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        regret = mean(cost("governor", e, 0.0)) - mean(cost(o, e, 0.0))
        fewer = mean(cost(o, e, 1.0)) - mean(cost(o, e, 0.0)) - mean(cost("governor", e, 1.0)) + mean(cost("governor", e, 0.0))
        print(f"{o:<22}{e:<11}{mean(cost('governor', e, PRICE)):>7.0f} vs {mean(cost(o, e, PRICE)):>6.0f}   "
              f"difference {t.mean_difference:>7.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<17}p={p:.4f}   "
              f"free: {regret:>7.0f}   fewer revisions per run: {fewer:.2f}")
    print_secondary(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
