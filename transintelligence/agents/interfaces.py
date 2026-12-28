"""Replaceable parts of `AdaptiveAgent` (docs/phase7-agency.md)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Protocol, Sequence

from transintelligence.core.observations import Observation
from transintelligence.core.states import State, StateHistory
from transintelligence.prediction import Prediction, Transition


@dataclass(frozen=True)
class ModelUpdate:
    """What a `ModelManager` did in response to one observed outcome."""

    action: str
    model_id: str | None = None
    reason: str = ""
    changed: bool = False  # the serving model was replaced, not merely refitted


class ModelManager(Protocol):
    """Owns the agent's dynamics model(s). The agent never needs to know
    whether this is a plain refitting learner or a full governor."""

    def known_actions(self) -> set[Hashable]: ...
    def predict(self, state: float, action: Hashable) -> Prediction | None: ...
    def reliable(self) -> bool: ...
    def observe(self, transition: Transition) -> ModelUpdate: ...


class ActionValues(Protocol):
    """Judges actions by more than the state they lead to next."""

    def prepare(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> None: ...
    def worth(self, prediction: Prediction) -> float: ...


class Perceiver(Protocol):
    def perceive(self, observations: Sequence[Observation], previous: State | None) -> State: ...


@dataclass(frozen=True)
class ReasoningContext:
    state: State
    history: StateHistory
    recalled: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Finding:
    """An *inference*, never an observation; `component` says who drew it."""

    component: str
    conclusion: Any
    confidence: float = 0.0
    explanation: str = ""


class ReasoningComponent(Protocol):
    """Wraps any existing reasoner. `applicable` lets the agent run only
    the mechanisms the current situation calls for."""

    name: str
    def applicable(self, context: ReasoningContext) -> bool: ...
    def run(self, context: ReasoningContext) -> Finding | None: ...


@dataclass(frozen=True)
class Probe:
    """A request to take `action` for its information, not its payoff."""

    action: Hashable
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Investigator(Protocol):
    def propose(self, state: float, models: ModelManager, actions: Sequence[Hashable], time: int) -> Probe | None: ...
    def observe(self, prediction: Prediction | None, transition: Transition) -> None: ...
    def revised(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> None:
        """Called after a different model starts serving: doubts about the
        old one need not apply to the new one."""
        ...
