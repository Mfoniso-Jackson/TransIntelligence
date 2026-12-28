"""Two more outside methods. Neither uses the state; the real data has none."""
from __future__ import annotations

import math
import random
from typing import Hashable, Sequence


class MovingAverage:
    """What practice often does: keep a moving average of each option, use
    the best, and try a random one for a share of steps."""

    def __init__(self, actions: Sequence[Hashable], share: float, weight: float) -> None:
        self.actions, self.share, self.weight = tuple(actions), share, weight
        self.level: dict[Hashable, float] = {}
        self.rng = random.Random("moving average")

    def choose(self, x: float, best_within) -> Hashable:
        untried = [a for a in self.actions if a not in self.level]
        if untried or self.rng.random() < self.share:
            return self.rng.choice(untried or self.actions)
        return max(self.actions, key=lambda a: best_within(self.level[a], self.level[a]))

    def observe(self, x: float, action: Hashable, y: float) -> None:
        old = self.level.get(action, y)
        self.level[action] = old + self.weight * (y - old)


class ChangeDetectingUCB:
    """UCB with a generalised likelihood ratio test per option, after
    Besson, Kaufmann, Maillard and Seznec, "Efficient Change-Point Detection
    for Tackling Piecewise-Stationary Bandits", JMLR 23, 2022: an option's
    history is dropped when the test finds a change in it, and options are
    tried in turn at a rate that grows with the changes found.

    Differences from the paper, which treats bounded rewards: outcomes are
    taken as Gaussian, with their noise estimated from successive
    differences; the threshold is the simple log(3 n^1.5 / delta), as in its
    experiments; to save time the test runs at every tenth outcome of an
    option, on splits spaced geometrically from both ends."""

    def __init__(self, actions: Sequence[Hashable], n_steps: int) -> None:
        self.actions = tuple(actions)
        self.log_t, self.delta = math.log(n_steps), 1.0 / math.sqrt(n_steps)
        self.base_rate = math.sqrt(len(self.actions) * self.log_t / n_steps)
        self.sums = {a: [0.0] for a in self.actions}  # running totals since the option's last restart
        self.last: dict[Hashable, float] = {}
        self.squares, self.pairs, self.time, self.changes, self.since = 0.0, 0, 0, 0, 0

    def _noise(self) -> float:
        return max(self.squares / (2 * self.pairs), 1e-12) if self.pairs else 1.0

    def choose(self, x: float, best_within) -> Hashable:
        for a in self.actions:
            if len(self.sums[a]) == 1:
                return a
        every = max(int(len(self.actions) / min(self.base_rate * math.sqrt(self.changes + 1), 1.0)), len(self.actions))
        turn = self.since % every
        if turn < len(self.actions):
            return self.actions[turn]
        noise = self._noise()

        def value(a: Hashable) -> float:
            n = len(self.sums[a]) - 1
            mean, width = self.sums[a][-1] / n, math.sqrt(2 * noise * math.log(max(self.time, 2)) / n)
            return best_within(mean - width, mean + width)

        return max(self.actions, key=value)

    def observe(self, x: float, action: Hashable, y: float) -> None:
        self.time += 1
        self.since += 1
        if action in self.last:
            self.squares += (y - self.last[action]) ** 2
            self.pairs += 1
        self.last[action] = y
        sums = self.sums[action]
        sums.append(sums[-1] + y)
        n = len(sums) - 1
        if n >= 10 and n % 10 == 0 and self._changed(sums, n):
            self.sums[action] = [0.0]
            self.changes += 1
            self.since = 0

    def _changed(self, sums: list[float], n: int) -> bool:
        limit = 2 * self._noise() * math.log(3 * n ** 1.5 / self.delta)
        step = 1
        while step <= n // 2:
            for s in (step, n - step):
                gap = sums[s] / s - (sums[n] - sums[s]) / (n - s)
                if s * (n - s) / n * gap * gap > limit:
                    return True
            step = max(step + 1, int(step * 1.15))
        return False
