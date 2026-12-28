"""The outside rival: discounted LinUCB (Russac, Vernade & Cappe, 2019),
a standard method for choosing actions from contexts in a changing world.
Each action has its own linear model. Old outcomes fade by `discount` per
trial, and actions are valued optimistically, by `bonus` standard errors.
The noise level is estimated, from equally discounted squared errors."""
from __future__ import annotations

import math
import random
from typing import Hashable, Sequence

from environments.transworld import LongLivedEnv
from experiments.exp21_adaptive_model_revision.run import GAMMAS
from experiments.exp29_long_lived_self_model.run import ACTIONS, PATTERNS, WARMUP


class DiscountedLinUCB:
    RIDGE = 0.1

    def __init__(self, actions: Sequence[Hashable], discount: float, bonus: float) -> None:
        self.actions, self.discount, self.bonus = tuple(actions), discount, bonus
        # Per action: sums of w, wx, wxx, wy, wxy, and of w^2, w^2 x, w^2 xx.
        self.sums = {a: [0.0] * 8 for a in self.actions}
        self.squares, self.weight = 0.0, 0.0

    def _estimate(self, action: Hashable, x: float) -> tuple[float, float]:
        """(mean, standard error in units of the noise)."""
        n, sx, sxx, sy, sxy, m, mx, mxx = self.sums[action]
        n, sxx = n + self.RIDGE, sxx + self.RIDGE
        det = n * sxx - sx * sx
        mean = ((sxx * sy - sx * sxy) + x * (n * sxy - sx * sy)) / det
        u, v = (sxx - sx * x) / det, (n * x - sx) / det  # V^-1 (1, x)
        ridge = self.RIDGE * (u * u + v * v)
        return mean, math.sqrt(max(u * u * m + 2 * u * v * mx + v * v * mxx + ridge, 0.0))

    def choose(self, x: float, best_within) -> Hashable:
        """`best_within(low, high)`: the best utility in that range."""
        noise = math.sqrt(self.squares / self.weight) if self.weight else 1.0

        def value(action):
            mean, error = self._estimate(action, x)
            width = self.bonus * noise * error
            return best_within(mean - width, mean + width)

        return max(self.actions, key=value)

    def observe(self, x: float, action: Hashable, y: float) -> None:
        g = self.discount
        error = y - self._estimate(action, x)[0]
        self.squares, self.weight = g * self.squares + error ** 2, g * self.weight + 1.0
        for s in self.sums.values():
            for i in range(5):
                s[i] *= g
            for i in range(5, 8):
                s[i] *= g * g
        s = self.sums[action]
        for i, v in enumerate((1.0, x, x * x, y, x * y, 1.0, x, x * x)):
            s[i] += v


def closest_to_zero(low: float, high: float) -> float:
    """The best of -x^2 on an interval."""
    x = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    return -x * x


def home_regret(settings: tuple[float, float], pattern: str, environment: str, seed: int, n_trials: int = 8000) -> float:
    env = LongLivedEnv(PATTERNS[pattern], n_trials, seed, GAMMAS[environment])
    bandit, rng, total = DiscountedLinUCB(ACTIONS, *settings), random.Random(f"{seed}/policy"), 0.0
    for t in range(n_trials):
        x = env.states[t]
        action = rng.choice(ACTIONS) if t < WARMUP else bandit.choose(x, closest_to_zero)
        if t >= WARMUP:
            total += env.regret(t, action)
        bandit.observe(x, action, env.outcome(t, action))
    return total
