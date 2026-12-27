"""A dynamics model that also reports its own predictive uncertainty
(Phase 7/8, docs/phase8-meta-intelligence.md).

Point predictions are delegated unchanged to the existing
`LinearDynamicsModel` / `NonlinearDynamicsModel`; this class adds only
what those two do not expose: a residual noise estimate and, from
textbook OLS theory, the parameter-uncertainty term
`sigma^2 * x' (X'X)^-1 x`. Noise is assumed Gaussian with one variance
shared by all actions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from operator import mul
from typing import Hashable, Iterable

from transintelligence.prediction import Prediction, Transition
from .model import LinearDynamicsModel, NonlinearDynamicsModel


class FunctionalForm(str, Enum):
    LINEAR = "linear"
    SIGNED_QUADRATIC = "signed_quadratic"

    def features(self, state: float) -> tuple[float, ...]:
        if self is FunctionalForm.LINEAR:
            return (1.0, state)
        return (1.0, state, state * abs(state))

    @property
    def n_parameters(self) -> int:
        return 2 if self is FunctionalForm.LINEAR else 3


_POINT_MODELS = {
    FunctionalForm.LINEAR: LinearDynamicsModel,
    FunctionalForm.SIGNED_QUADRATIC: NonlinearDynamicsModel,
}


def _invert(matrix: list[list[float]]) -> list[list[float]] | None:
    """Gauss-Jordan inverse of a small symmetric matrix; None if singular."""
    n = len(matrix)
    rows = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        p = rows[col][col]
        if abs(p) < 1e-10:
            return None
        rows[col] = [v / p for v in rows[col]]
        for r in range(n):
            if r != col:
                f = rows[r][col]
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col])]
    return [row[n:] for row in rows]


@dataclass(frozen=True)
class ProbabilisticDynamicsModel:
    form: FunctionalForm
    point_model: LinearDynamicsModel | NonlinearDynamicsModel
    noise_sigma: float
    n_samples: int
    samples_per_action: dict[Hashable, int] = field(default_factory=dict)
    _inverse_gram: dict[Hashable, list[list[float]]] = field(default_factory=dict, repr=False)

    @classmethod
    def fit(cls, transitions: Iterable[Transition], form: FunctionalForm = FunctionalForm.LINEAR,
            min_samples_per_action: int | None = None, min_sigma: float = 1e-6) -> "ProbabilisticDynamicsModel | None":
        """None when no action has enough data. The default minimum is
        two more observations than coefficients: an exactly-determined
        fit has zero residuals and would report zero noise."""
        minimum = max(min_samples_per_action or form.n_parameters + 2, form.n_parameters + 1)
        by_action: dict[Hashable, list[Transition]] = {}
        for t in transitions:
            by_action.setdefault(t.action, []).append(t)
        by_action = {a: ts for a, ts in by_action.items() if len(ts) >= minimum}
        point = _POINT_MODELS[form].fit([(t.state, t.action, t.next_state) for ts in by_action.values() for t in ts])

        inverse: dict[Hashable, list[list[float]]] = {}
        counts: dict[Hashable, int] = {}
        sse, dof = 0.0, 0
        p = form.n_parameters
        for action in list(point.coefficients):
            columns = list(zip(*(form.features(t.state) for t in by_action[action])))
            gram = [[sum(map(mul, a, b)) for b in columns] for a in columns]
            b = point.coefficients[action]
            action_sse = sum((t.next_state - sum(map(mul, b, x))) ** 2 for t, x in zip(by_action[action], zip(*columns)))
            inv = _invert(gram)
            if inv is None:
                del point.coefficients[action]
                continue
            inverse[action] = inv
            counts[action] = len(by_action[action])
            sse += action_sse
            dof += counts[action] - p
        if not inverse:
            return None
        return cls(form, point, max(math.sqrt(sse / dof), min_sigma), sum(counts.values()), counts, inverse)

    def known_actions(self) -> set[Hashable]:
        return self.point_model.known_actions()

    def predict(self, state: float, action: Hashable) -> float:
        """Satisfies the existing `Predictor` protocol."""
        return self.point_model.predict(state, action)

    def predict_distribution(self, state: float, action: Hashable, model_id: str = "") -> Prediction:
        mean = self.point_model.predict(state, action)
        inv = self._inverse_gram[action]
        # x' (X'X)^-1 x written out: this runs for every action at every step.
        leverage = inv[0][0] + 2 * inv[0][1] * state + inv[1][1] * state * state
        if self.form is FunctionalForm.SIGNED_QUADRATIC:
            q = state * abs(state)
            leverage += 2 * (inv[0][2] + inv[1][2] * state) * q + inv[2][2] * q * q
        return Prediction(action, mean, self.noise_sigma, self.noise_sigma * math.sqrt(max(leverage, 0.0)), model_id)
