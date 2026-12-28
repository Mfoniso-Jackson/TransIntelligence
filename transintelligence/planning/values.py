"""`LookaheadValues`: what an action is worth when its effects last
(docs/phase10-transfer.md).

`RecedingHorizonPlanner` scores only the state a plan ends in, so it
cannot weigh a cost now against a benefit later. This adds up rewards
along the way: finite-horizon dynamic programming (Bellman, 1957) on a
grid over the one-number state, using whatever the models currently
predict. Values between grid points are interpolated. Work grows with the
horizon, not exponentially in it.
"""
from __future__ import annotations

import math
from typing import Callable, Hashable, Sequence

from transintelligence.prediction import Prediction

_NODES = ((-math.sqrt(3.0), 1 / 6), (0.0, 2 / 3), (math.sqrt(3.0), 1 / 6))  # Gauss-Hermite


class LookaheadValues:
    """`reward(action, next_state)` is what one step pays. `horizon` 1
    looks no further than that. Outside [`low`, `high`] values continue in
    a straight line. The table is rebuilt every `refresh` steps, because
    the models it rests on change."""

    def __init__(self, reward: Callable[[Hashable, float], float], horizon: int, low: float, high: float,
                 points: int = 25, refresh: int = 5) -> None:
        if horizon < 1 or points < 2 or refresh < 1 or not low < high:
            raise ValueError("need horizon >= 1, points >= 2, refresh >= 1 and low < high")
        self.reward, self.horizon, self.low, self.refresh = reward, horizon, low, refresh
        self.width = (high - low) / (points - 1)
        self.table = [0.0] * points  # of the steps after the next one
        self._built: int | None = None

    def prepare(self, models, actions: Sequence[Hashable], time: int) -> None:
        """Call before `worth`, once the models know every action."""
        if self.horizon == 1 or self._built is not None and time - self._built < self.refresh:
            return
        self._built = time
        cells = []
        for i in range(len(self.table)):
            row = []
            for a in actions:
                p = models.predict(self.low + i * self.width, a)
                reached = [(w, p.mean + p.aleatoric_sigma * z) for z, w in _NODES]
                row.append((sum(w * self.reward(a, y) for w, y in reached),
                            [(w * (1 - f), w * f, j) for w, y in reached for j, f in (self._place(y),)]))
            cells.append(row)
        table = [0.0] * len(self.table)
        for _ in range(self.horizon - 1):
            table = [max(r + sum(u * table[j] + v * table[j + 1] for u, v, j in to) for r, to in row) for row in cells]
        self.table = table

    def worth(self, prediction: Prediction) -> float:
        """Expected total reward of taking the predicted action, then
        choosing well. Averages over the outcome's noise only: like the
        agent's other utilities it takes the models at their word, and
        leaves doubt about them to the investigator, which would otherwise
        count it twice."""
        total = 0.0
        for z, w in _NODES:
            y = prediction.mean + prediction.aleatoric_sigma * z
            total += w * self.reward(prediction.action, y)
            if self.horizon > 1:
                j, f = self._place(y)
                total += w * ((1 - f) * self.table[j] + f * self.table[j + 1])
        return total

    def _place(self, y: float) -> tuple[int, float]:
        at = (y - self.low) / self.width
        j = min(max(int(at), 0), len(self.table) - 2)
        return j, at - j
