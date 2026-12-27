"""A self-model learned from the agent's own record of being right or
wrong (docs/phase9-self-model.md).

`SelfModel` assumes how likely an answer is to go out of date, by how
much, and for how long a new answer will be of use. `LearnedSelfModel`
starts from the same assumptions and revises them: each time a model is
replaced, it looks back at the answers the outgoing model had carried
over from before, and records which had held and which had failed.
"""
from __future__ import annotations

import math
from typing import Callable, Hashable, Sequence

from .self_model import SelfAssessment, SelfModel, SelfModelInvestigator, SelfReporting


class LearnedSelfModel(SelfModel):
    """`shift` and `lifetime` are prior guesses, each worth one
    observation, at the size of a change and the steps between revisions.
    `learn_which` and the other flags turn off what is learned, for ablation."""

    def __init__(self, shift: float, lifetime: float, min_checks: int = 2, strength: float = 2.0,
                 learn_which: bool = True, learn_size: bool = True, learn_lifetime: bool = True) -> None:
        super().__init__(shift)
        self.initial_shift, self.initial_lifetime = shift, lifetime
        self.min_checks, self.strength = min_checks, strength
        self.learn_which, self.learn_size, self.learn_lifetime = learn_which, learn_size, learn_lifetime
        self.held: dict[Hashable, int] = {}
        self.failed: dict[Hashable, int] = {}
        self.revisions = 0
        self._squared_moves: list[float] = []

    def prior(self, action: Hashable, relearned: int, held: int) -> float:
        """The action's own record, shrunk towards the record of all
        actions, then updated by what has been seen since this change."""
        if not self.learn_which:
            return super().prior(action, relearned, held)
        failed, total = sum(self.failed.values()), sum(self.failed.values()) + sum(self.held.values())
        overall = (1 + failed) / (2 + total)
        own = self.failed.get(action, 0)
        weight = own + self.held.get(action, 0) + self.strength
        rate = (own + self.strength * overall) / weight
        return (weight * rate + relearned) / (weight + relearned + held)

    def horizon(self, time: int, total_steps: int) -> float:
        lifetime = (self.initial_lifetime + time) / (1 + self.revisions) if self.learn_lifetime else self.initial_lifetime
        return min(lifetime, super().horizon(time, total_steps))

    def record(self, assessments: dict[Hashable, SelfAssessment], moved: dict[Hashable, float]) -> None:
        """Called when a model is replaced. `assessments` are the outgoing
        model's last; `moved` is how far each answer ended from where it
        stood when that model took over. Unchecked answers teach nothing."""
        self.revisions += 1
        for action, own in assessments.items():
            if own.checks < self.min_checks:
                continue
            if not own.from_before or own.doubt > 0.5:
                self.failed[action] = self.failed.get(action, 0) + 1
                self._squared_moves.append(moved.get(action, 0.0) ** 2)
            else:
                self.held[action] = self.held.get(action, 0) + 1
        if self.learn_size:
            self.shift = math.sqrt((self.initial_shift ** 2 + sum(self._squared_moves)) / (1 + len(self._squared_moves)))


class RecordKeepingInvestigator(SelfModelInvestigator):
    """Decides as `SelfModelInvestigator` does, and keeps the record."""

    def __init__(self, self_model: LearnedSelfModel, utility: Callable[[float], float], total_steps: int, **options) -> None:
        super().__init__(self_model, utility, total_steps, **options)
        self._last: dict[Hashable, SelfAssessment] = {}
        self._at_start: dict[Hashable, float] = {}   # answers at state 0 when the present model took over
        self._latest: dict[Hashable, float] = {}

    def assess(self, models: SelfReporting) -> dict[Hashable, SelfAssessment]:
        own = super().assess(models)
        self._last = own if models.revised else {}
        self._latest = {a: models.predict(0.0, a).mean for a in own}
        return own

    def revised(self, models: SelfReporting, actions: Sequence[Hashable], time: int) -> None:
        # The first model carried nothing over, so its replacement only starts the record.
        self.self_model.record(self._last, {a: v - self._at_start.get(a, v) for a, v in self._latest.items()})
        self._at_start, self._last = dict(self._latest), {}
