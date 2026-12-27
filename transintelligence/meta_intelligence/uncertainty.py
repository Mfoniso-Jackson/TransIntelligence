"""Keeps different kinds of "not sure" apart
(docs/phase8-meta-intelligence.md).

`assess_uncertainty` reports each quantity in its own field and never
combines them, because they call for different responses: epistemic
uncertainty is reduced by more data, aleatoric is not, miscalibration
means the stated numbers are wrong, and misspecification or shift mean
the model is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Sequence

from transintelligence.prediction import Prediction, Transition
from transintelligence.verification import CalibrationResult, CalibrationStatus, CalibrationVerifier


@dataclass(frozen=True, slots=True)
class ResidualRecord:
    """One prediction scored against its outcome. `z` is the residual in
    units of the model's own claimed total sigma at the time."""

    time: int
    state: float
    action: Hashable
    residual: float
    z: float

    @classmethod
    def score(cls, prediction: Prediction, transition: Transition) -> "ResidualRecord":
        residual = transition.next_state - prediction.mean
        return cls(transition.time, transition.state, transition.action, residual, residual / prediction.total_sigma)


@dataclass(frozen=True)
class UncertaintyReport:
    aleatoric_sigma: float | None           # claimed irreducible noise
    epistemic_sigma: float | None           # mean parameter uncertainty over the scored predictions
    empirical_rmse: float | None            # what the errors actually were
    mean_z: float | None                    # bias in sigma units: far from 0 suggests shift or misspecification
    calibration: CalibrationResult
    n_observations: int

    @property
    def sufficient_evidence(self) -> bool:
        return self.calibration.status is not CalibrationStatus.INSUFFICIENT_DATA

    @property
    def overconfident(self) -> bool:
        """Miscalibrated in the harmful direction: too few hits."""
        c = self.calibration
        return c.status is CalibrationStatus.MISCALIBRATED and c.observed_coverage < c.claimed_coverage


def assess_uncertainty(residuals: Sequence[ResidualRecord], predictions: Sequence[Prediction] = (),
                       verifier: CalibrationVerifier = CalibrationVerifier()) -> UncertaintyReport:
    """Reuses `CalibrationVerifier` on standardised residuals, whose
    claimed sigma is 1 by construction."""
    n = len(residuals)
    calibration = verifier.verify([r.z for r in residuals], claimed_sigma=1.0)
    k = len(predictions)
    return UncertaintyReport(
        sum(p.aleatoric_sigma for p in predictions) / k if k else None,
        sum(p.epistemic_sigma for p in predictions) / k if k else None,
        math.sqrt(sum(r.residual ** 2 for r in residuals) / n) if n else None,
        sum(r.z for r in residuals) / n if n else None,
        calibration, n,
    )
