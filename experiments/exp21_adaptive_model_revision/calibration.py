"""Tunes experiment 21's baselines on seeds 1000-1011, which the
evaluation never uses, so the governor is compared against tuned rather
than arbitrary baselines. Each setting is scored by its mean over
scenario-environment cells of regret relative to the family's best
setting in that cell.

Run: PYTHONPATH=. python experiments/exp21_adaptive_model_revision/calibration.py
"""
from __future__ import annotations

from statistics import mean

from experiments.exp21_adaptive_model_revision.baselines import HardResetManager, ParallelChallengerManager
from experiments.exp21_adaptive_model_revision.run import GAMMAS, average, run_all
from transintelligence.agents import RefittingModelManager

CALIBRATION_SEEDS = tuple(range(1000, 1012))
WINDOWS = (100, 200, 400, 800)
CUSUM_SETTINGS = ((30, 0), (30, 40), (60, 40), (100, 40), (200, 40))
TUNING_SCENARIOS = ("stationary", "abrupt_mild", "abrupt_severe", "recurring")


def main() -> None:
    families = {
        "B_sliding_window": (WINDOWS, lambda w: (lambda form, schedule: RefittingModelManager(form, window=w))),
        "C_cusum_reset (burn-in, settle)": (CUSUM_SETTINGS, lambda c: (lambda form, schedule: HardResetManager(form, *c))),
        "D_parallel_challenger": (WINDOWS, lambda w: (lambda form, schedule: ParallelChallengerManager(form, w))),
    }
    conditions = {f"{name}/{v}": make(v) for name, (values, make) in families.items() for v in values}
    results = run_all(conditions, TUNING_SCENARIOS, seeds=CALIBRATION_SEEDS)
    for name, (values, _) in families.items():
        print(f"\n{name}: mean regret")
        print(f"{'setting':>10}" + "".join(f"{e[:6] + ' ' + s:>22}" for e in GAMMAS for s in TUNING_SCENARIOS)
              + f"{'relative score':>16}")
        table = {w: [average(results[f"{name}/{w}", s, e], "regret") for e in GAMMAS for s in TUNING_SCENARIOS]
                 for w in values}
        best = [min(column) for column in zip(*table.values())]
        for w, row in table.items():
            score = mean((r + 10) / (b + 10) for r, b in zip(row, best))  # +10 keeps near-zero cells from dominating
            print(f"{str(w):>10}" + "".join(f"{r:>22.1f}" for r in row) + f"{score:>16.2f}")


if __name__ == "__main__":
    main()
