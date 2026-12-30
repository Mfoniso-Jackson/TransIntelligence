"""LinUCB for language models, exploring at random instead of by optimism (see experiment 46).

`own`: every model's estimate gets its own draw. `shared`: one draw a question moves all by that many standard errors.
Both for discounted LinUCB (experiment 39) and for the LinUCB that learns its forgetting (experiment 40), the strongest rival there.
"""
from __future__ import annotations

import struct
from itertools import product

import numpy as np

from experiments.exp39_routing_models.routing import LinUCB
from experiments.exp41_test_first.players import StartedLearns


class _Draws:
    """The draws come from the world's first outcome and `replicate`, so every world has its own."""

    rng = None

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        if self.rng is None:
            self.rng = np.random.default_rng((47, self.replicate, self.shared, *struct.pack("d", y)))
        super().observe(x, model, y, step)

    def draw(self, k: int):
        return self.rng.normal() if self.shared else self.rng.normal(size=k)


class RandomLinUCB(_Draws, LinUCB):
    def __init__(self, k: int, size: int, shared: bool, replicate: int, discount: float, spread: float, ridge: float) -> None:
        super().__init__(k, size, discount, spread, ridge)
        self.shared, self.replicate = shared, replicate

    def choose(self, x: np.ndarray, step: int) -> int:
        mean, error = self._estimate(x)
        return int((mean + self.draw(len(mean)) * self.bonus * (self.squares / self.weight) ** 0.5 * error).argmax())


class RandomLearns(_Draws, StartedLearns):
    def __init__(self, k: int, size: int, shared: bool, replicate: int, spread: float, ridge: float, fade: float) -> None:
        super().__init__(k, size, spread, ridge, fade)
        self.shared, self.replicate = shared, replicate

    def choose(self, x: np.ndarray, step: int) -> int:
        mean, variance = self._opinions(x)
        w = self._trust()
        centre = w @ mean
        spread = w @ (variance * self.squares / self.weight + (mean - centre) ** 2)
        return int((centre + self.draw(len(centre)) * self.bonus * np.sqrt(spread)).argmax())


SPREADS, RIDGES = (0.03, 0.1, 0.3, 1.0), (10.0, 30.0)


def make(name: str, replicate: int = 0):
    """'linucb own 0.998 0.3 30.0' (discount, spread, ridge) or 'learns shared 0.1 10.0 0.95' (spread, ridge, fade)."""
    family, style, *numbers = name.split()
    cls, numbers = {"linucb": RandomLinUCB, "learns": RandomLearns}[family], [float(v) for v in numbers]
    return lambda k, size, n: cls(k, size, style == "shared", replicate, *numbers)


FAMILIES = {(f, s): [f"{f} {s} {a} {b} {c}" for a, b, c in grid] for s in ("own", "shared") for f, grid in (
    ("linucb", list(product((1.0, 0.999, 0.998, 0.997), SPREADS, RIDGES))), ("learns", list(product(SPREADS, RIDGES, (0.95, 1.0)))))}
