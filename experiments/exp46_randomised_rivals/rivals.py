"""Discounted linear bandits that explore at random instead of by optimism.

Both use the estimate and the two-matrix standard error of `DiscountedLinUCB`, after Kim and Tewari (2020) as described by
Werge et al. (2026), with the noise level estimated as for our LinUCB, so that `spread` means the same at any scale.
- `own`: every action's estimate is moved by its own draw (Thompson sampling, D-LinTS seen from the actions).
- `shared`: one draw a step moves all estimates by that many standard errors (D-RandLinUCB).
"""
from __future__ import annotations

import math
import random
from typing import Hashable

from experiments.exp33_transfer.linucb import DiscountedLinUCB
from experiments.exp34_expecting_drift.players import Player, discounted


class RandomisedLinear(DiscountedLinUCB):
    def __init__(self, actions, discount: float, spread: float, shared: bool) -> None:
        super().__init__(actions, discount, spread)
        self.shared, self.rng = shared, random.Random(f"{discount}/{spread}/{shared}")

    def choose(self, x: float, best_within) -> Hashable:
        noise = self.bonus * (math.sqrt(self.squares / self.weight) if self.weight else 1.0)
        draw = self.rng.gauss(0.0, 1.0)

        def value(action):
            mean, error = self._estimate(action, x)
            guess = mean + noise * error * (draw if self.shared else self.rng.gauss(0.0, 1.0))
            return best_within(guess, guess)

        return max(self.actions, key=value)


def player(style: str, discount: float, spread: float) -> Player:
    if style == "optimism":
        return discounted(discount, spread)
    return Player(bandit=lambda actions: RandomisedLinear(actions, discount, spread, style == "shared"))


STYLES = ("optimism", "own", "shared")
DISCOUNTS = (0.98, 0.99, 0.995, 0.998, 0.999)
SPREADS = (0.25, 0.5, 1.0, 2.0)
GRID = {f"{s} {d} {w}": (s, d, w) for s in STYLES for d in DISCOUNTS for w in SPREADS}
