"""Worlds where what is done now matters later (experiment 36,
docs/phase10-transfer.md).

- `stock`: perishable goods. Orders have a fixed price, so buying in bulk
  pays, but only over several steps. Two rival bulk suppliers deliver
  amounts that change.
- `upkeep`: a machine wears. Repairs cost more than they bring at once
  and pay back later. Two rival repairs work with changing success.

They differ in structure: an order adds to the state, whatever it is, and
a repair takes away a share of it. In both, one of three watched sources
also pushes the state, and the agent is not told which, or that any does.
Halfway or so, a different source takes over.

What happens to the four actions' effects is the `kind`:

    drift     they wander
    jumps     now and then one takes a new value
    outages   now and then one nearly fails for a while, then recovers

Controls, in each of which one ability should be useless:

    still     nothing changes, and the driving source stays the same
    undriven  no source matters; effects drift
    free      actions have no price, so looking ahead gains nothing; effects drift
"""
from __future__ import annotations

import random

from transintelligence.core.observations import Observation

WORLDS = ("stock", "upkeep")
CHANGES = ("drift", "jumps", "outages")
CONTROLS = ("still", "undriven", "free")
SOURCES = ("source_a", "source_b", "source_c")


class LastingWorld:
    low, high = -15.0, 25.0  # the range of states worth planning for

    def __init__(self, world: str, kind: str, n_steps: int, seed: int) -> None:
        if world not in WORLDS or kind not in CHANGES + CONTROLS:
            raise ValueError(f"no such world: {world}/{kind}")
        rng = random.Random(f"lasting/{world}/{kind}/{seed}")
        self.world, self.kind, self.n_steps = world, kind, n_steps
        if world == "stock":
            self.prices = {"wait": 0.0, "small": 3.0 + rng.uniform(0, 1), "bulk_a": 5.0 + rng.uniform(-1, 1), "bulk_b": 5.0 + rng.uniform(-1, 1)}
            self.base, self.coupling = rng.uniform(1.5, 2.5), -rng.uniform(0.8, 1.6)
        else:
            self.prices = {"run": 0.0, "clean": 1.5 + rng.uniform(0, 1), "repair_a": 5.0 + rng.uniform(-1, 1), "repair_b": 5.0 + rng.uniform(-1, 1)}
            self.base, self.coupling = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.6)
        if kind == "free":
            self.prices = dict.fromkeys(self.prices, 0.0)
        if kind == "undriven":
            self.coupling = 0.0
        self.actions = tuple(self.prices)
        self.success = {a: self._path(rng) for a in self.actions}  # 1 is nominal
        self.noise = [rng.gauss(0.0, 0.5) for _ in range(n_steps)]
        self.seen = {s: [rng.random() >= 0.15 for _ in range(n_steps + 1)] for s in SOURCES}
        self.levels = {}
        for s in SOURCES:
            value, self.levels[s] = 0.0, []
            for _ in range(n_steps + 1):
                value = 0.7 * value + rng.gauss(0.0, 0.7)
                self.levels[s].append(value)
        self.drivers = rng.sample(SOURCES, 2)
        self.handover = n_steps + 1 if kind == "still" else int(n_steps * rng.uniform(0.4, 0.6))
        self.step_index, self.state = 0, 3.0

    def _path(self, rng: random.Random) -> list[float]:
        level, down, path = rng.uniform(0.6, 1.2), False, []
        for _ in range(self.n_steps):
            if self.kind in ("drift", "undriven", "free"):
                level += rng.gauss(0.0, 0.02)
                level = 0.6 - level if level < 0.3 else 2.6 - level if level > 1.3 else level
            elif self.kind == "jumps" and rng.random() < 1 / 400:
                level = rng.uniform(0.3, 1.3)
            elif self.kind == "outages":
                down = rng.random() > 1 / 100 if down else rng.random() < 1 / 500
            path.append(0.1 if down else level)
        return path

    # -- what the agent is told ----------------------------------------

    def reward(self, action: str, level: float) -> float:
        """Known to the agent: what a step pays, given where it ends."""
        if self.world == "stock":
            return -self.prices[action] - (0.25 * level if level > 0 else -2.0 * level)
        return -self.prices[action] - 0.6 * max(level, 0.0)

    def observe(self) -> list[Observation]:
        t = self.step_index
        return [Observation("target", "level", self.state, "gauge")] + [
            Observation(s, "level", self.levels[s][t], "gauge") for s in SOURCES if self.seen[s][t]]

    # -- what is hidden ------------------------------------------------

    def driver(self, step: int) -> str:
        return self.drivers[step >= self.handover]

    def push(self) -> float:
        return self.coupling * self.levels[self.driver(self.step_index)][self.step_index]

    def effect(self, pushed: float, action: str) -> float:
        """Expected next state, from the state with the push added in."""
        s = self.success[action][self.step_index]
        if self.world == "stock":
            return 0.9 * pushed - self.base + {"wait": 0.0, "small": 3.0, "bulk_a": 8.0, "bulk_b": 8.0}[action] * s
        removed = min({"run": 0.0, "clean": 0.25, "repair_a": 0.75, "repair_b": 0.75}[action] * s, 0.95)
        return (0.97 - 0.97 * removed) * pushed + self.base

    def act(self, action: str) -> None:
        self.state = self.effect(self.state + self.push(), action) + self.noise[self.step_index]
        self.step_index += 1
