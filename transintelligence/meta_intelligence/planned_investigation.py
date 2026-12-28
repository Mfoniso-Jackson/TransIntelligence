"""Investigating when actions have prices and lasting effects
(docs/phase10-transfer.md).

The investigators ask which action leads to the best next state. With
`ActionValues` that is the wrong question: what matters is what an action
is worth from here on. `PlannedInvestigator` lets any of them ask that
instead, by showing them predictions of worth.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Hashable, Sequence

from transintelligence.agents.interfaces import ActionValues, Investigator, Probe
from transintelligence.prediction import Prediction, Transition


@dataclass(frozen=True)
class PredictedWorth:
    """The models, as seen through `values`. Uncertainty about the next
    state becomes uncertainty about worth, in proportion to how much worth
    depends on it. Everything else is passed on."""

    models: Any
    values: ActionValues

    def predict(self, state: float, action: Hashable) -> Prediction | None:
        p = self.models.predict(state, action)
        if p is None:
            return None
        step = max(p.epistemic_sigma, 1e-6)
        worth = self.values.worth(p)
        slope = (self.values.worth(replace(p, mean=p.mean + step)) - self.values.worth(replace(p, mean=p.mean - step))) / (2 * step)
        return replace(p, mean=worth, aleatoric_sigma=max(abs(slope) * p.aleatoric_sigma, 1e-9),
                       epistemic_sigma=abs(slope) * p.epistemic_sigma)

    def answer_sources(self) -> dict:
        """Only for managers whose stated uncertainty holds all their doubt,
        such as `DriftingModelManager`. A self-model would check inherited
        answers against outcomes, which are states and not worths."""
        sources = self.models.answer_sources()
        if any(s.from_before for s in sources.values()):
            raise ValueError("cannot judge inherited answers by worth; use a manager such as DriftingModelManager")
        return sources

    def __getattr__(self, name: str) -> Any:
        return getattr(self.models, name)


class PlannedInvestigator:
    """`inner` should take worth at face value: utility(x) = x."""

    def __init__(self, inner: Investigator, values: ActionValues) -> None:
        self.inner, self.values = inner, values

    def propose(self, state: float, models: Any, actions: Sequence[Hashable], time: int) -> Probe | None:
        if not set(actions) <= models.known_actions():
            return None  # `values` cannot be prepared yet
        return self.inner.propose(state, PredictedWorth(models, self.values), actions, time)

    def observe(self, prediction: Prediction | None, transition: Transition) -> None:
        self.inner.observe(prediction, transition)

    def revised(self, models: Any, actions: Sequence[Hashable], time: int) -> None:
        self.inner.revised(models, actions, time)
