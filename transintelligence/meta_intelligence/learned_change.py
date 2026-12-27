"""Value-of-information probing that learns how its world changes
instead of assuming it (docs/phase8-meta-intelligence.md).

`ValueOfInformationInvestigator` is told how often and how much things
change, and lets a reassuring result about one action say nothing about
the others. In experiment 22 it therefore kept paying to watch a world
that was not changing.
"""
from __future__ import annotations

import math
from typing import Callable, Hashable, Sequence

from transintelligence.agents.interfaces import ModelManager, Probe
from transintelligence.prediction import Prediction, Transition
from .investigation import ValueOfInformationInvestigator


class LearningInvestigator(ValueOfInformationInvestigator):
    """Keeps a Bayesian filter over what has happened since the serving
    model was learned: nothing, a change to every action, or a change to
    one particular action. Because the first two explain all actions at
    once, a probe that finds nothing new is reassuring about all of them,
    to the extent that changes have been shared so far.

    Three quantities start from priors and are updated at each revision:

    - the rate of change (`initial_hazard`, worth one change observed);
    - its size (`initial_shift`, worth one action's change), from how far
      the new model's predictions moved;
    - how often a change is shared by all actions (even odds, worth two
      changes).

    It learns from the governor's revisions, so a false revision counts as
    a change and an undetected change as none. At most one unresolved
    change is considered at a time."""

    def __init__(self, cost: float, utility: Callable[[float], float], initial_hazard: float, initial_shift: float,
                 total_steps: int, **options) -> None:
        if initial_hazard <= 0:
            raise ValueError("initial_hazard must be positive; a rate of zero could never be revised")
        super().__init__(cost, utility, initial_hazard, initial_shift, total_steps, **options)
        self.initial_hazard, self.initial_shift = initial_hazard, initial_shift
        self.shared = 0.5
        self._shared_weight = 1.0        # out of 2 + number of revisions
        self._revisions = 0
        self._moved: list[float] = []    # squared movement of each relearned action's prediction
        self._started: int | None = None
        self._now = 0
        self._all = 0.0                          # P(every action has changed)
        self._one: dict[Hashable, float] = {}    # P(only this action has changed)
        self._stale: dict[Hashable, float] = {}  # doubt left over about actions an ancestor answers for
        self._before: dict[Hashable, Prediction] = {}
        self._before_state = 0.0

    # -- the filter ----------------------------------------------------

    def _advance(self, time: int) -> None:
        if self._started is None:
            self._started = self._now = time
        steps = time - self._now
        if steps <= 0:
            return
        self._now = time
        self.hazard = (1.0 + self._revisions) / (1.0 / self.initial_hazard + time - self._started)
        unchanged = max(1.0 - self._all - sum(self._one.values()), 0.0)
        new = unchanged * (1.0 - (1.0 - self.hazard) ** steps)
        self._all += new * self.shared
        for action in self._one:
            self._one[action] += new * (1.0 - self.shared) / len(self._one)

    def change_probability(self, action: Hashable, time: int) -> float:
        self._advance(time)
        return max(self._all + self._one.get(action, 0.0), self._stale.get(action, 0.0))

    def observe(self, prediction: Prediction | None, transition: Transition) -> None:
        if prediction is None:
            return
        self._advance(transition.time)
        self._track(prediction, transition.time)
        if prediction.inherited:
            return  # says nothing about the serving model
        base = prediction.total_sigma ** 2
        wide = base + self.shift_sigma ** 2
        squared = (transition.next_state - prediction.mean) ** 2
        ratio = math.exp(min(0.5 * math.log(base / wide) + 0.5 * squared * (1 / base - 1 / wide), 50.0))
        unchanged = max(1.0 - self._all - sum(self._one.values()), 1e-12)
        everything = self._all * ratio
        one = {a: p * (ratio if a == transition.action else 1.0) for a, p in self._one.items()}
        total = unchanged + everything + sum(one.values())
        self._all = everything / total
        self._one = {a: p / total for a, p in one.items()}

    def _track(self, prediction: Prediction, time: int) -> None:
        if not prediction.inherited:
            self._stale.pop(prediction.action, None)

    # -- learning ------------------------------------------------------

    def _propose(self, state: float, models: ModelManager, actions: Sequence[Hashable], time: int) -> Probe | None:
        for action in actions:
            self._one.setdefault(action, 0.0)
        self._before = {a: p for a in actions for p in (models.predict(state, a),) if p is not None}
        self._before_state = state
        return super()._propose(state, models, actions, time)

    def revised(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> None:
        self._advance(time)
        doubt = {a: self.change_probability(a, time) for a in actions}
        single = max(self._one.values(), default=0.0)
        if self._all + single > 0:
            self._shared_weight += self._all / (self._all + single)
            self._revisions += 1
            self.shared = self._shared_weight / (2.0 + self._revisions)
        self._stale = {}
        for action in actions:
            new, old = models.predict(self._before_state, action), self._before.get(action)
            if new is None:
                continue
            if new.inherited:
                self._stale[action] = doubt[action]
            elif old is not None and doubt[action] > 0.5:
                self._moved.append((new.mean - old.mean) ** 2)
        self.shift_sigma = math.sqrt((self.initial_shift ** 2 + sum(self._moved)) / (1 + len(self._moved)))
        self._all = 0.0
        self._one = dict.fromkeys(self._one, 0.0)
