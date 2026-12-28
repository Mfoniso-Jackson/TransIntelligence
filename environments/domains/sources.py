"""Choosing which source to trust with a question (experiment 33,
docs/phase10-transfer.md).

Each trial a question of known difficulty goes to one of six sources, and
its answer turns out right or wrong. It differs from the project's own
environments in that:

- an outcome is 0 or 1, so a single one says very little and the noise
  depends on the mean;
- a source goes slowly out of date, until it is revised, at a random time,
  to a new and possibly worse standard;
- the chance of a right answer is a logistic curve in difficulty.
"""
from __future__ import annotations

import math
import random


class SourcesDomain:
    name = "sources"
    actions = tuple(f"source_{i}" for i in range(1, 7))
    sign = 1.0

    def __init__(self, n_trials: int, seed: int) -> None:
        rng = random.Random(f"{seed}/sources")
        self._noise = random.Random(f"{seed}/sources/noise")
        self.difficulty = [rng.random() for _ in range(n_trials)]
        self.skill: dict[str, list[tuple[float, float]]] = {}
        for a in self.actions:
            level, slope = rng.uniform(0.0, 4.0), rng.uniform(0.0, 4.0)
            self.skill[a] = []
            for _ in range(n_trials):
                if rng.random() < 1 / 1200:
                    level, slope = rng.uniform(0.0, 4.0), rng.uniform(0.0, 4.0)
                level -= 1 / 1000
                self.skill[a].append((level, slope))

    def state(self, trial: int) -> float:
        return self.difficulty[trial]

    def expected(self, trial: int, action: str) -> float:
        level, slope = self.skill[action][trial]
        return 1.0 / (1.0 + math.exp(slope * self.difficulty[trial] - level))

    def step(self, trial: int, action: str) -> float:
        return float(self._noise.random() < self.expected(trial, action))
