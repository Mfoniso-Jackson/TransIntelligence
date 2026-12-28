"""Routing orders to trading venues (experiment 33, docs/phase10-transfer.md).

Each trial an order of some size must go to one of five venues. The cost,
in basis points, is the venue's spread plus an impact that grows with the
square root of size, which is the usual empirical shape. It differs from
the project's own environments in that:

- noise has heavy tails, and its level comes in calm and turbulent spells;
- spreads drift all the time, and each venue's liquidity also dries up and
  returns at random, which raises both spread and impact;
- cost is not linear in the state shown (the size), and size is skewed.

Prices are synthetic. Nothing here is a claim about real venues.
"""
from __future__ import annotations

import math
import random


class OrderRoutingDomain:
    name = "order_routing"
    actions = tuple(f"venue_{i}" for i in range(1, 6))
    sign = -1.0

    def __init__(self, n_trials: int, seed: int) -> None:
        rng = random.Random(f"{seed}/order_routing")
        self.sizes = [rng.lognormvariate(0.0, 0.6) for _ in range(n_trials)]
        self._noise = random.Random(f"{seed}/order_routing/noise")
        self.spread: dict[str, list[float]] = {}
        self.impact: dict[str, list[float]] = {}
        for a in self.actions:
            spread, impact = rng.uniform(2.0, 6.0), rng.uniform(2.0, 6.0)
            drift, dry = 0.0, False
            self.spread[a], self.impact[a] = [], []
            for _ in range(n_trials):
                drift += -drift / 1000 + rng.gauss(0.0, 0.01)
                dry = rng.random() > 1 / 300 if dry else rng.random() < 1 / 900
                self.spread[a].append(spread * math.exp(drift) * (1.5 if dry else 1.0))
                self.impact[a].append(impact * (2.0 if dry else 1.0))
        self.volatility, turbulent = [], False
        for _ in range(n_trials):
            turbulent = rng.random() > 1 / 150 if turbulent else rng.random() < 1 / 600
            self.volatility.append(3.0 if turbulent else 1.5)

    def state(self, trial: int) -> float:
        return self.sizes[trial]

    def expected(self, trial: int, action: str) -> float:
        return self.spread[action][trial] + self.impact[action][trial] * math.sqrt(self.sizes[trial])

    def step(self, trial: int, action: str) -> float:
        # Student's t with 3 degrees of freedom.
        r = self._noise
        t = r.gauss(0, 1) / math.sqrt(sum(r.gauss(0, 1) ** 2 for _ in range(3)) / 3)
        return self.expected(trial, action) + self.volatility[trial] * t
