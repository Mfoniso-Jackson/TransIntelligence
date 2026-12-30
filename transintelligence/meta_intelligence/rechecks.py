"""Never give up on an action for good.

A manager can be certain and wrong: an action was having a bad spell when it was
last tried, and nothing it does afterwards would tell it so. In experiment 42 that
cost five days on the second-best route. The retry rule of `SelfModelInvestigator`
did not help: it measures doubt in units of the noise, and where noise is small beside the
differences between actions, doubt never grows large enough.

`BoundedRechecks` adds a floor under any investigator. An action is tried again
once the time since its last try, times `budget`, reaches what the try is believed to cost.
So a poor action is retried rarely and a close one often, and each action costs at
most about `budget` per step, in units of the outcome, however wrong the belief. If a retry
comes out better than the best action was believed to be, the action is tried again at once, up to
`follow_ups` times in a row, so that the model can learn that it was wrong.

With `first_look`, an action that was believed the best and then did worse than expected, by over
`surprise` predicted standard deviations, is tried again after that many steps, then after twice as many, and
so on, until the budget's own interval is shorter. (Merely losing first place is no reason: where there is a
state, that happens all the time.) Most bad spells pass; this finds out at a cost that grows with the logarithm of the time.

Retrying at intervals that depend on the gap is an old idea in bandits
(forced exploration; Lai and Robbins, 1985). Nothing here is new but the use.
"""
from __future__ import annotations

import math
from typing import Callable, Hashable, Protocol, Sequence

from transintelligence.agents.interfaces import Probe


class RemembersOutcomes(Protocol):
    def last_outcome(self, action: Hashable) -> tuple[int, float] | None:
        """When the action was last tried, and what came of it."""


class BoundedRechecks:
    """Wraps an investigator, which is asked first."""

    def __init__(self, inner, utility: Callable[[float], float], budget: float, follow_ups: int = 20,
                 first_look: int | None = None, surprise: float = 3.0) -> None:
        if budget <= 0 or follow_ups < 0 or first_look is not None and first_look < 1 or surprise <= 0:
            raise ValueError("need budget > 0, follow_ups >= 0, first_look >= 1 and surprise > 0")
        self.inner, self.utility, self.budget, self.follow_ups = inner, utility, budget, follow_ups
        self.first_look, self.surprise = first_look, surprise
        self._wait: dict[Hashable, int] = {}   # until the next look at an action that let us down
        self._bar: dict[Hashable, float] = {}  # and what would make up for that
        self._expected: tuple[Hashable, float, int] | None = None  # the best, the least it should bring, and when
        self._pursued: Hashable | None = None  # the action whose retries are being followed up
        self._row = 0                          # how often in a row
        self._asked_at, self._to_beat = -1, 0.0

    def propose(self, state, models, actions: Sequence[Hashable], time: int) -> Probe | None:
        probe = self.inner.propose(state, models, actions, time)
        if probe is not None:
            self._pursued = None  # the inner investigator follows up its own
            return probe
        beliefs = {a: p for a in actions if (p := models.predict(state, a)) is not None}
        if not beliefs:
            return None
        worth = {a: self.utility(p.mean) for a, p in beliefs.items()}
        best = max(worth, key=worth.get)
        if self.first_look is not None:
            self._note_surprise(models)
            mean, spread = beliefs[best].mean, self.surprise * beliefs[best].total_sigma
            # the worse end of the expected range: outcomes and utilities may have different units
            self._expected = best, min(self.utility(mean - spread), self.utility(mean + spread)), time
        pursued = self._pursued
        if pursued is not None and pursued != best and pursued in worth and self._row < self.follow_ups:
            last = models.last_outcome(pursued)
            if last is not None and last[0] >= self._asked_at and self.utility(last[1]) > self._to_beat:
                self._row, self._asked_at, self._to_beat = self._row + 1, time, worth[best]
                return Probe(pursued, "the last retry did better than the best was believed to")
        self._pursued = None
        late = {}  # how far beyond its interval each action is, as a ratio
        for a in worth:
            last = models.last_outcome(a)
            if a != best and last is not None:
                interval = min((worth[best] - worth[a]) / self.budget, self._wait.get(a, math.inf))
                late[a] = (time - last[0]) / max(interval, 1.0)
        action = max(late, key=late.get, default=None)
        if action is None or late[action] < 1.0:
            return None
        if action in self._wait:
            self._wait[action] *= 2
        self._pursued, self._row, self._asked_at, self._to_beat = action, 0, time, worth[best]
        return Probe(action, f"not tried for {time - models.last_outcome(action)[0]} steps")

    def _note_surprise(self, models: RemembersOutcomes) -> None:
        if self._expected is None:
            return
        action, least, asked_at = self._expected
        last = models.last_outcome(action)
        if last is not None and last[0] >= asked_at:
            got = self.utility(last[1])
            if action in self._wait:
                if got >= self._bar[action]:  # as good as it used to be
                    del self._wait[action], self._bar[action]
            elif got < least:
                self._wait[action], self._bar[action] = self.first_look, least

    def observe(self, prediction, transition) -> None:
        self.inner.observe(prediction, transition)

    def revised(self, models, actions, time: int) -> None:
        self.inner.revised(models, actions, time)
