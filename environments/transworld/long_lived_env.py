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
                 mean_interval: int = 200, noise_sigma: float = 0.3, tilts: float = 0.0) -> None:
        """Changes come at intervals uniform between half and one and a
        half times `mean_interval`. New effects are uniform on [-2.2, 2.2].
        `tilts` is the probability that a change is instead a tilt, which
        leaves the effect alone and redraws how the action responds to the
        state: a slope uniform on [0.4, 1.6], so the errors it causes
        differ in sign from state to state."""
        rng = random.Random(f"{seed}/changes")
        points, t = [], 0
        while (t := t + rng.randint(mean_interval // 2, mean_interval + mean_interval // 2)) < n_trials:
            points.append(t)
        self.effects = [dict(NUDGES)]
        self.slopes = [dict.fromkeys(NUDGES, 1.0)]
        self.changed: list[frozenset[str]] = []
        for i in range(len(points)):
            actions = frozenset(pattern(i, len(points), rng))
            self.changed.append(actions)
            tilt = rng.random() < tilts if 0 < tilts < 1 else bool(tilts)
            redrawn, low, high = (self.slopes, 0.4, 1.6) if tilt else (self.effects, -2.2, 2.2)
            kept = self.effects if tilt else self.slopes
            redrawn.append({a: rng.uniform(low, high) if a in actions else v for a, v in redrawn[-1].items()})
            kept.append(kept[-1])
        super().__init__(RegimeSchedule("long_lived", lambda t: 1.0, tuple(points)), n_trials, seed, gamma, noise_sigma)

    def expected_next(self, trial: int, state: float, action: str) -> float:
        i = bisect_right(self.schedule.change_points, trial)
        return self.slopes[i][action] * state + self.effects[i][action] - self.gamma * state * abs(state)
