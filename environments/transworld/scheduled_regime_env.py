"""Control environment with an arbitrary regime schedule, for experiments
21 and 22 (docs/adaptive-model-governance.md).

Dynamics match `RegimeShiftControlEnv` (gamma=0) and
`NonlinearRegimeShiftControlEnv` (gamma>0): `next = s + scale(t)*nudge -
gamma*s*|s| + noise`. Three things differ. The schedule is any function
of the trial, so gradual and recurring shifts are possible. Feedback can
be missing or late. And every random draw is indexed by trial from its
own stream, so all agents given the same seed face identical states,
noise and feedback whatever they do, which makes comparisons paired.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from .resource_control_env import NUDGES


@dataclass(frozen=True)
class RegimeSchedule:
    name: str
    scale: Callable[[int], float]
    change_points: tuple[int, ...] = ()        # first trial of each new regime (or of a drift)
    noise_multiplier: Callable[[int], float] = lambda trial: 1.0
    affected: frozenset[str] | None = None     # actions the schedule applies to; None: all of them


class ScheduledRegimeEnv:
    def __init__(self, schedule: RegimeSchedule, n_trials: int, seed: int, gamma: float = 0.0,
                 noise_sigma: float = 0.3, state_range: tuple[float, float] = (-5.0, 5.0),
                 feedback_probability: float = 1.0, feedback_delay: int = 0, target: float = 0.0) -> None:
        self.schedule, self.n_trials, self.gamma, self.target = schedule, n_trials, gamma, target
        self.feedback_delay = feedback_delay
        states, noise, feedback = (random.Random(f"{seed}/{stream}") for stream in ("state", "noise", "feedback"))
        self.states = [states.uniform(*state_range) for _ in range(n_trials)]
        self.noise = [noise.gauss(0.0, noise_sigma) * schedule.noise_multiplier(t) for t in range(n_trials)]
        self.feedback = [feedback.random() < feedback_probability for _ in range(n_trials)]

    def expected_next(self, trial: int, state: float, action: str) -> float:
        affected = self.schedule.affected is None or action in self.schedule.affected
        scale = self.schedule.scale(trial) if affected else 1.0
        return state + scale * NUDGES[action] - self.gamma * state * abs(state)

    def outcome(self, trial: int, action: str) -> float:
        return self.expected_next(trial, self.states[trial], action) + self.noise[trial]

    def regret(self, trial: int, action: str) -> float:
        """Expected reward lost against the best action. Noise cancels."""
        losses = {a: (self.expected_next(trial, self.states[trial], a) - self.target) ** 2 for a in NUDGES}
        return losses[action] - min(losses.values())
