"""Choosing a route among other travellers who are also learning
(experiment 33, docs/phase10-transfer.md).

Each day 200 others and the agent pick one of five routes. A route's time
rises steeply with its load (the Bureau of Public Roads curve). It differs
from the project's own environments in that:

- most change is made by the other travellers, who move towards routes
  that have been fast lately, so what was best tends not to stay best;
- from time to time an incident cuts a route's capacity for a while, and
  the others then spread the effect to every other route;
- time depends on the state shown (the share of travellers out that day)
  through a power of four.
"""
from __future__ import annotations

import random


class CongestionDomain:
    name = "congestion"
    actions = tuple(f"route_{i}" for i in range(1, 6))
    sign = -1.0
    OTHERS = 200

    def __init__(self, n_trials: int, seed: int) -> None:
        rng = self._rng = random.Random(f"{seed}/congestion")
        self._noise = random.Random(f"{seed}/congestion/noise")
        self.demand = [rng.uniform(0.5, 1.0) for _ in range(n_trials)]
        self.free = {a: rng.uniform(10.0, 20.0) for a in self.actions}
        self.capacity = {a: rng.uniform(25.0, 60.0) for a in self.actions}
        self.incident = dict.fromkeys(self.actions, 1.0)      # share of capacity left
        self.route = [rng.choice(self.actions) for _ in range(self.OTHERS)]
        self.recent = dict(self.free)                         # times as the others remember them
        self.count = {a: self.route.count(a) for a in self.actions}
        for _ in range(300):                                  # let the others settle first
            self._others_learn(rng.uniform(0.5, 1.0))

    def _time(self, action: str, demand: float, extra: float = 0.0) -> float:
        load = self.count[action] * demand + extra
        return self.free[action] * (1 + 0.15 * (load / (self.capacity[action] * self.incident[action])) ** 4)

    def _others_learn(self, demand: float) -> None:
        for a in self.actions:
            self.recent[a] += 0.1 * (self._time(a, demand) - self.recent[a])
            if self.incident[a] < 1.0:
                if self._rng.random() < 1 / 250:
                    self.incident[a] = 1.0
            elif self._rng.random() < 1 / 1500:
                self.incident[a] = self._rng.uniform(0.4, 0.7)
        for i in range(self.OTHERS):
            if self._rng.random() < 0.01:
                best = min(self.actions, key=lambda a: self.recent[a] + self._rng.gauss(0.0, 2.0))
                self.count[self.route[i]] -= 1
                self.count[best] += 1
                self.route[i] = best

    def state(self, trial: int) -> float:
        return self.demand[trial]

    def expected(self, trial: int, action: str) -> float:
        return self._time(action, self.demand[trial], 1.0)

    def step(self, trial: int, action: str) -> float:
        outcome = self.expected(trial, action) * (1 + self._noise.gauss(0.0, 0.1))
        self._others_learn(self.demand[trial])
        return outcome
