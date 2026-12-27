"""A control environment that changes many times, for experiment 29
(docs/phase9-self-model.md).

Dynamics are `ScheduledRegimeEnv`'s, but each action has its own effect
and at every change point some actions draw a new one. Which actions do
follows a pattern that persists over the run, so an agent can learn from
experience which of its answers tend to go out of date.
"""
from __future__ import annotations

import random
from bisect import bisect_right
from typing import Callable, Sequence

from .resource_control_env import NUDGES
from .scheduled_regime_env import RegimeSchedule, ScheduledRegimeEnv

# (number of the change from 0, total changes, rng) -> actions given a new effect
ChangePattern = Callable[[int, int, random.Random], Sequence[str]]


class LongLivedEnv(ScheduledRegimeEnv):
    def __init__(self, pattern: ChangePattern, n_trials: int, seed: int, gamma: float = 0.0,
                 mean_interval: int = 200, noise_sigma: float = 0.3) -> None:
        """Changes come at intervals uniform between half and one and a
        half times `mean_interval`. New effects are uniform on [-2.2, 2.2]."""
        rng = random.Random(f"{seed}/changes")
        points, t = [], 0
        while (t := t + rng.randint(mean_interval // 2, mean_interval + mean_interval // 2)) < n_trials:
            points.append(t)
        self.effects = [dict(NUDGES)]
        self.changed: list[frozenset[str]] = []
        for i in range(len(points)):
            actions = frozenset(pattern(i, len(points), rng))
            self.changed.append(actions)
            self.effects.append({a: rng.uniform(-2.2, 2.2) if a in actions else e for a, e in self.effects[-1].items()})
        super().__init__(RegimeSchedule("long_lived", lambda t: 1.0, tuple(points)), n_trials, seed, gamma, noise_sigma)

    def expected_next(self, trial: int, state: float, action: str) -> float:
        effects = self.effects[bisect_right(self.schedule.change_points, trial)]
        return state + effects[action] - self.gamma * state * abs(state)
