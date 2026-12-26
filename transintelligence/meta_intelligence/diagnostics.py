"""Works out *why* a model is making errors before anything reacts to
them (docs/phase8-meta-intelligence.md).

Two complementary alarms, both existing kernel primitives:

- `CUSUMTemporalReasoner` on signed standardised residuals: a shift in
  their mean.
- `CalibrationVerifier` on the most recent ones: errors larger than the
  model claims, whatever their sign. It catches shifts whose per-action
  effects cancel in the signed mean.

An alarm only says errors are abnormal. The onset is then located by a
maximum-likelihood variance change-point scan, and the pattern after it
decides the label. Labels are heuristics, not certainties: soon after an
alarm, abrupt and gradual change are genuinely hard to tell apart.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from itertools import product
from typing import Iterator, Sequence

from transintelligence.core.states import State, StateHistory
from transintelligence.reasoning.causal import ordinary_least_squares
from transintelligence.reasoning.temporal import CUSUMTemporalReasoner
from transintelligence.verification import CalibrationVerifier
from .uncertainty import ResidualRecord, assess_uncertainty

_T0 = datetime(2000, 1, 1, tzinfo=timezone.utc)  # logical steps become seconds after this


class ErrorPattern(str, Enum):
    HEALTHY = "healthy"
    RANDOM_ERROR = "random_error"                  # isolated large errors, no pattern
    TRANSIENT_NOISE = "transient_noise"            # errors rose, then returned to normal
    GRADUAL_DEGRADATION = "gradual_degradation"
    ABRUPT_CHANGE = "abrupt_change"
    MISSPECIFICATION = "misspecification"          # stable, systematic structure in the errors
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class Diagnosis:
    pattern: ErrorPattern
    onset_time: int | None = None
    alarms: tuple[str, ...] = ()
    recent_mean_z2: float | None = None  # about 1 when the model is right
    explanation: str = ""

    @property
    def calls_for_revision(self) -> bool:
        return self.pattern in (ErrorPattern.GRADUAL_DEGRADATION, ErrorPattern.ABRUPT_CHANGE,
                                ErrorPattern.MISSPECIFICATION)


def estimate_onset(z: Sequence[float], min_segment: int = 5) -> int:
    """Index where the mean square of `z` most plausibly changed, by
    maximum likelihood for a zero-mean Gaussian with one variance change."""
    n = len(z)
    if n < 2 * min_segment:
        return 0
    prefix = [0.0]
    for v in z:
        prefix.append(prefix[-1] + v * v)
    best, best_cost = 0, float("inf")
    for i in range(min_segment, n - min_segment + 1):
        before = max(prefix[i] / i, 1e-9)
        after = max((prefix[n] - prefix[i]) / (n - i), 1e-9)
        cost = i * math.log(before) + (n - i) * math.log(after)
        if cost < best_cost:
            best, best_cost = i, cost
    return best


def structure_p_value(residuals: Sequence[ResidualRecord]) -> float:
    """Tests whether residuals still depend on the state after removing
    each action's mean: an F-test of `s` and `s|s|` against no effect. A
    correct functional form leaves none, and a change in what an action
    does moves its mean but not this. Uses the chi-squared(2) limit of
    the F statistic, so it is slightly anti-conservative at small n."""
    groups: dict = {}
    for r in residuals:
        groups.setdefault(r.action, []).append(r)
    rows, targets, k = [], [], 0
    for members in groups.values():
        if len(members) < 2:
            continue
        k += 1
        m = len(members)
        ms = sum(r.state for r in members) / m
        mq = sum(r.state * abs(r.state) for r in members) / m
        mr = sum(r.residual for r in members) / m
        for r in members:
            rows.append([r.state - ms, r.state * abs(r.state) - mq])
            targets.append(r.residual - mr)
    dof = len(rows) - k - 2
    if dof < 10:
        return 1.0
    try:
        b1, b2 = ordinary_least_squares(rows, targets)
    except ValueError:
        return 1.0
    total = sum(t * t for t in targets)
    sse = sum((t - b1 * x[0] - b2 * x[1]) ** 2 for x, t in zip(rows, targets))
    if sse <= 0:
        return 0.0
    return math.exp(-0.5 * (total - sse) / (sse / dof))


def consistent_error_p_value(residuals: Sequence[ResidualRecord], resamples: int = 999) -> float:
    """Tests whether each action's errors lean to one side. A model whose
    action effects have changed misses the same way each time an action is
    repeated; louder symmetric noise does not. The null, that every sign
    is a coin flip, assumes nothing about how large the noise is or
    whether that varies. Actions seen once carry no evidence, so with no
    repeats the result is 1. Exact up to 10 residuals, otherwise a
    deterministic Monte Carlo estimate."""
    groups: dict = {}
    for r in residuals:
        groups.setdefault(r.action, []).append(r.z)
    repeated = [g for g in groups.values() if len(g) > 1]
    if not repeated:
        return 1.0

    def statistic(flips: Iterator[float]) -> float:
        return sum(sum(v * next(flips) for v in g) ** 2 / len(g) for g in repeated)

    n = sum(len(g) for g in repeated)
    observed = statistic(iter([1.0] * n)) * (1 - 1e-12)
    if n <= 10:
        return sum(statistic(iter(f)) >= observed for f in product((1.0, -1.0), repeat=n)) / 2 ** n
    rng = random.Random(0)
    hits = sum(statistic(iter(rng.choices((1.0, -1.0), k=n))) >= observed for _ in range(resamples))
    return (hits + 1) / (resamples + 1)


@dataclass(frozen=True)
class ModelDiagnostics:
    min_observations: int = 20
    recent: int = 10
    calibration_windows: tuple[int, ...] = (20, 60)
    calibration_alpha: float = 1e-3
    outlier_z: float = 4.0
    normal_mean_z2: float = 2.0   # recent errors below this count as "back to normal"
    structure_alpha: float = 1e-3
    use_cusum: bool = True
    use_calibration: bool = True
    reasoner: CUSUMTemporalReasoner = field(default_factory=CUSUMTemporalReasoner)

    def alarms(self, residuals: Sequence[ResidualRecord]) -> tuple[str, ...]:
        raised = []
        if self.use_cusum and len(residuals) > self.reasoner.burn_in:
            history = StateHistory([State("residual", {"z": r.z}, _T0 + timedelta(seconds=r.time), id="")
                                    for r in residuals])
            if self.reasoner.change_points(history, "z"):
                raised.append("cusum")
        if self.use_calibration:
            for window in self.calibration_windows:
                if len(residuals) < window:
                    break
                verifier = CalibrationVerifier(alpha=self.calibration_alpha, min_observations=window)
                if assess_uncertainty(residuals[-window:], verifier=verifier).overconfident:
                    raised.append(f"calibration_{window}")
                    break
        return tuple(raised)

    def diagnose(self, residuals: Sequence[ResidualRecord]) -> Diagnosis:
        n = len(residuals)
        if n < self.min_observations:
            return Diagnosis(ErrorPattern.INSUFFICIENT_DATA, explanation=f"only {n} scored predictions")
        z = [r.z for r in residuals]
        recent = sum(v * v for v in z[-self.recent:]) / self.recent
        alarms = self.alarms(residuals)
        structured = self._persistent_structure(residuals)

        if structured:
            return Diagnosis(ErrorPattern.MISSPECIFICATION, residuals[0].time, alarms, recent,
                             "errors depend on the state in the same way throughout")
        if not alarms:
            outliers = sum(abs(v) > self.outlier_z for v in z)
            if outliers:
                return Diagnosis(ErrorPattern.RANDOM_ERROR, None, (), recent, f"{outliers} isolated large errors")
            return Diagnosis(ErrorPattern.HEALTHY, None, (), recent)
        onset = estimate_onset(z)
        if recent < self.normal_mean_z2:
            return Diagnosis(ErrorPattern.TRANSIENT_NOISE, residuals[onset].time, alarms, recent,
                             "errors have returned to normal")
        pattern = ErrorPattern.GRADUAL_DEGRADATION if self._looks_gradual(z) else ErrorPattern.ABRUPT_CHANGE
        return Diagnosis(pattern, residuals[onset].time, alarms, recent)

    def _persistent_structure(self, residuals: Sequence[ResidualRecord]) -> bool:
        """Present in both halves separately, so not caused by a change
        partway through."""
        half = len(residuals) // 2
        return (half >= 30
                and structure_p_value(residuals[:half]) < self.structure_alpha
                and structure_p_value(residuals[half:]) < self.structure_alpha)

    def _looks_gradual(self, z: Sequence[float]) -> bool:
        """Compares the best step in |z| against the best flat-then-ramp
        (equal parameter counts, so fit alone decides)."""
        y = [abs(v) for v in z]
        n = len(y)
        if n < 20:
            return False
        mean_y = sum(y) / n
        step = hinge = 0.0  # variance explained by the best fit of each shape
        for knot in range(5, n - 5, max(1, n // 60)):
            for ramp in (False, True):
                x = [0.0] * knot + [float(i) if ramp else 1.0 for i in range(1, n - knot + 1)]
                mean_x = sum(x) / n
                sxx = sum(v * v for v in x) - n * mean_x * mean_x
                sxy = sum(u * v for u, v in zip(x, y)) - n * mean_x * mean_y
                explained = sxy * sxy / sxx
                if ramp:
                    hinge = max(hinge, explained)
                else:
                    step = max(step, explained)
        total = sum((v - mean_y) ** 2 for v in y)
        # Require a clear likelihood advantage; a step is the simpler story.
        return hinge > step and n / 2 * math.log((total - step) / (total - hinge)) > 2.0
