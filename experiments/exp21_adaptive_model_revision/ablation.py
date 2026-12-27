"""Experiment 21, ablation: which parts of the governor earn their keep?
Each variant removes exactly one. Same seeds, environments and decision
rule as `run.py`.

- no_recall: retired models are never re-tested (RQ5).
- no_evidence_test: promote a challenger on any lead, not a likelihood
  threshold.
- no_calibration: CUSUM on signed residuals is the only alarm (RQ2).
- no_cusum: the calibration test is the only alarm.
- no_suspension: keep acting on a grossly failing model.

Run: PYTHONPATH=. python experiments/exp21_adaptive_model_revision/ablation.py
"""
from __future__ import annotations

from experiments.exp21_adaptive_model_revision.run import (
    CONDITIONS, GAMMAS, governor, print_comparisons, print_regret, print_secondary, run_all,
)
from transintelligence.meta_intelligence import ModelDiagnostics

VARIANTS = {
    "E_governor": CONDITIONS["E_governor"],
    "no_recall": lambda form, schedule: governor(form, recall_retired=False),
    "no_evidence_test": lambda form, schedule: governor(form, require_evidence=False),
    "no_calibration": lambda form, schedule: governor(form, ModelDiagnostics(use_calibration=False)),
    "no_cusum": lambda form, schedule: governor(form, ModelDiagnostics(use_cusum=False)),
    "no_suspension": lambda form, schedule: governor(form, suspend_mean_z2=None),
}
ABLATION_SCENARIOS = ("stationary", "noise_burst", "abrupt_mild", "abrupt_severe", "gradual_severe", "recurring")


def main() -> None:
    results = run_all(VARIANTS, ABLATION_SCENARIOS)
    print_regret(results, VARIANTS, ABLATION_SCENARIOS, GAMMAS)
    print_comparisons(results, "E_governor", list(VARIANTS)[1:], ABLATION_SCENARIOS, GAMMAS)
    print_secondary(results, VARIANTS, ABLATION_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
