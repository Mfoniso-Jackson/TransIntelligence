"""Records for what a model *predicted* and what was then *observed*
(Phase 7, docs/phase7-agency.md).

`Predictor.predict` (`reasoning/interfaces.py`) returns a bare number,
which cannot say which model produced it or how sure that model was.
`Prediction` is that missing record. It is deliberately a separate type
from `Observation` and `State`: a predicted value must never be mistaken
for an observed one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable


@dataclass(frozen=True, slots=True)
class Transition:
    """One observed `(state, action) -> next_state` outcome at logical
    time `time` (a step counter, not a wall clock)."""

    state: float
    action: Hashable
    next_state: float
    time: int = 0


@dataclass(frozen=True, slots=True)
class Prediction:
    """A predictive distribution's mean plus its two *separate* sources
    of spread. `aleatoric_sigma` is outcome noise that more data will not
    remove; `epistemic_sigma` is parameter uncertainty that it will. Both
    are conditional on the model's own functional form being right --
    neither says anything about misspecification or distribution shift."""

    action: Hashable
    mean: float
    aleatoric_sigma: float
    epistemic_sigma: float = 0.0
    model_id: str = ""
    inherited: bool = False  # produced by an ancestor because the serving model never saw this action

    @property
    def total_sigma(self) -> float:
        return math.sqrt(self.aleatoric_sigma ** 2 + self.epistemic_sigma ** 2)
