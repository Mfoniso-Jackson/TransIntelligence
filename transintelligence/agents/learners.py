"""`RefittingModelManager`: the simplest learning rule that closes the
Phase 7 loop. It refits one model on a schedule and has no notion of its
own reliability; Phase 8's `AdaptiveModelGovernor` replaces it behind the
same `ModelManager` protocol."""
from __future__ import annotations

from collections import deque
from typing import Hashable

from transintelligence.prediction import Prediction, Transition
from transintelligence.world_models import FunctionalForm, ProbabilisticDynamicsModel
from .interfaces import ModelUpdate


class RefittingModelManager:
    def __init__(self, form: FunctionalForm = FunctionalForm.LINEAR, refit_interval: int = 20,
                 window: int | None = None) -> None:
        if refit_interval < 1:
            raise ValueError("refit_interval must be at least 1")
        self.form = form
        self.refit_interval = refit_interval
        self.transitions: deque[Transition] = deque(maxlen=window)
        self.model: ProbabilisticDynamicsModel | None = None
        self.version = 0
        self.rows_fitted = 0
        self._since_refit = 0

    def known_actions(self) -> set[Hashable]:
        return self.model.known_actions() if self.model is not None else set()

    def predict(self, state: float, action: Hashable) -> Prediction | None:
        if self.model is None or action not in self.model.point_model.coefficients:
            return None
        return self.model.predict_distribution(state, action, f"refit_v{self.version}")

    def reliable(self) -> bool:
        return self.model is not None

    def observe(self, transition: Transition) -> ModelUpdate:
        self.transitions.append(transition)
        self._since_refit += 1
        if self._since_refit < self.refit_interval:
            return ModelUpdate("retain", f"refit_v{self.version}" if self.model else None)
        self._since_refit = 0
        return self._refit()

    def _refit(self) -> ModelUpdate:
        self.rows_fitted += len(self.transitions)
        model = ProbabilisticDynamicsModel.fit(self.transitions, self.form)
        if model is None:
            self.model = None
            return ModelUpdate("insufficient_data")
        self.model = model
        self.version += 1
        return ModelUpdate("update", f"refit_v{self.version}", "scheduled refit")
