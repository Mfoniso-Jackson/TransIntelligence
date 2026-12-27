"""A small world for testing the whole architecture at once (experiment
23, docs/adaptive-model-governance.md).

Entities: a `tank` the agent controls and three `source_*` entities it
can only watch. One source secretly drives the tank; the others are
decoys. Each step

    tank' = 0.8 * tank + coupling * driver + scale(t) * nudge(action) + noise

and each source follows its own AR(1) process. The
agent is told neither that a driver exists nor which source it is, and
neither when `scale` flips sign (recurring regimes) nor when a different
source becomes the driver. Each source reading is missing with
probability `missing` and the tank's own reading is noisy. The leak (0.8)
keeps the tank bounded even under a policy that pushes the wrong way.

Exogenous draws are indexed by step, so agents given one seed face the
same sources, noise and missingness, though their tank levels differ.
"""
from __future__ import annotations

import random

from transintelligence.core.observations import Observation

from .resource_control_env import NUDGES

SOURCES = ("source_a", "source_b", "source_c")
LEAK = 0.8


class IntegratedWorld:
    def __init__(self, n_steps: int, seed: int, regime_length: int = 400, driver_switch: int = 1000,
                 coupling: float = 1.0, noise_sigma: float = 0.3, reading_sigma: float = 0.1,
                 missing: float = 0.15) -> None:
        self.n_steps, self.regime_length, self.driver_switch, self.coupling = n_steps, regime_length, driver_switch, coupling
        rng = {name: random.Random(f"{seed}/{name}") for name in ("noise", "reading", "missing", "driver", *SOURCES)}
        self.noise = [rng["noise"].gauss(0.0, noise_sigma) for _ in range(n_steps)]
        self.reading_noise = [rng["reading"].gauss(0.0, reading_sigma) for _ in range(n_steps + 1)]
        self.seen = {s: [rng["missing"].random() >= missing for _ in range(n_steps + 1)] for s in SOURCES}
        self.levels: dict[str, list[float]] = {}
        for s in SOURCES:
            value, path = 0.0, []
            for _ in range(n_steps + 1):
                value = 0.7 * value + rng[s].gauss(0.0, 0.7)
                path.append(value)
            self.levels[s] = path
        self.drivers = rng["driver"].sample(SOURCES, 2)
        self.step_index = 0
        self.tank = 0.0

    def scale(self, step: int) -> float:
        return 1.0 if (step // self.regime_length) % 2 == 0 else -1.0

    def driver(self, step: int) -> str:
        return self.drivers[0] if step < self.driver_switch else self.drivers[1]

    def observe(self) -> list[Observation]:
        t = self.step_index
        readings = [Observation("tank", "level", self.tank + self.reading_noise[t], "gauge")]
        readings += [Observation(s, "level", self.levels[s][t], "gauge") for s in SOURCES if self.seen[s][t]]
        return readings

    def expected_next(self, action: str) -> float:
        t = self.step_index
        return LEAK * self.tank + self.coupling * self.levels[self.driver(t)][t] + self.scale(t) * NUDGES[action]

    def regret(self, action: str) -> float:
        losses = {a: self.expected_next(a) ** 2 for a in NUDGES}
        return losses[action] - min(losses.values())

    def act(self, action: str) -> None:
        self.tank = self.expected_next(action) + self.noise[self.step_index]
        self.step_index += 1
