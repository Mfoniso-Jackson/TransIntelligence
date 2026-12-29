"""Two rivals made for a changing world, and streams that come topic by topic."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from experiments.exp39_routing_models.routing import WARMUP, Stream, make_stream

KINDS = ("steady", "decline", "dearer", "topics")


class Pareto:
    """The learner of ParetoBandit (Taberner-Miller, 2026, arXiv 2604.00136,
    algorithm 1): LinUCB, forgetting counted per model, and more doubt about
    models not chosen lately, up to `V_MAX` times the variance. Left out, for want of a
    use here: its budget pacer (worth already has a price for cost) and
    its head start from old records (nobody gets one)."""

    V_MAX = 200.0

    def __init__(self, n_models: int, size: int, forget: float, bonus: float, ridge: float) -> None:
        d = size + 1
        self.g, self.bonus = forget, bonus
        self.inverse = np.repeat(np.eye(d)[None] / ridge, n_models, 0)
        self.b, self.last = np.zeros((n_models, d)), np.zeros(n_models)

    def choose(self, x: np.ndarray, step: int) -> int:
        u = self.inverse @ x
        variance = (u @ x) / np.maximum(self.g ** (step - self.last), 1 / self.V_MAX)
        return int(((u * self.b).sum(1) + self.bonus * np.sqrt(np.maximum(variance, 0.0))).argmax())

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        old = self.g ** (step + 1 - self.last[model])
        inverse = self.inverse[model] / old
        u = inverse @ x
        self.inverse[model] = inverse - np.outer(u, u) / (1 + u @ x)
        self.b[model] = old * self.b[model] + y * x
        self.last[model] = step + 1


class LearnsItsForgetting:
    """LinUCB that learns how fast to forget. One regression per discount, all fed the same
    outcomes; each is trusted by how well it foretold them (`fade` lets
    that trust change), and the choice uses their weighted opinion."""

    DISCOUNTS = (1.0, 0.9995, 0.999, 0.998, 0.997, 0.995, 0.99)

    def __init__(self, n_models: int, size: int, bonus: float, ridge: float, fade: float) -> None:
        d, r = size + 1, len(self.DISCOUNTS)
        self.g, self.bonus, self.fade = np.array(self.DISCOUNTS), bonus, fade
        self.ridge = ridge * np.eye(d)
        self.v, self.b = np.zeros((r, n_models, d, d)), np.zeros((r, n_models, d))
        self.log_trust = np.zeros(r)
        self.squares, self.weight = 0.0, 0.0

    def _opinions(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.linalg.solve(self.v + self.ridge, np.broadcast_to(x, self.b.shape)[..., None])[..., 0]
        return (u * self.b).sum(2), np.maximum(u @ x, 0.0)

    def _trust(self) -> np.ndarray:
        w = np.exp(self.log_trust - self.log_trust.max())
        return w / w.sum()

    def choose(self, x: np.ndarray, step: int) -> int:
        mean, variance = self._opinions(x)
        w = self._trust()
        centre = w @ mean
        spread = w @ (variance * self.squares / self.weight + (mean - centre) ** 2)
        return int((centre + self.bonus * np.sqrt(spread)).argmax())

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        mean, variance = self._opinions(x)
        error = y - mean[:, model]
        self.squares += float(self._trust() @ error ** 2)
        self.weight += 1.0
        expected = self.squares / self.weight * (1 + variance[:, model])
        self.log_trust = self.fade * self.log_trust - 0.5 * (np.log(expected) + error ** 2 / expected)
        self.log_trust -= self.log_trust.max()
        self.v *= self.g[:, None, None, None]
        self.b *= self.g[:, None, None]
        self.v[:, model] += np.outer(x, x)
        self.b[:, model] += y * x


def by_topic(rows: np.ndarray, topics: Sequence[str], seed: int) -> np.ndarray:
    """The warm-up as it was, then one topic after another, in random order."""
    rng = np.random.default_rng(seed)
    rest = rows[WARMUP:]
    names = np.array(topics)[rest]
    parts = [rest[names == t] for t in rng.permutation(np.unique(names))]
    return np.concatenate([rows[:WARMUP], *parts])


def stream_of(data, topics: Sequence[str], rows: np.ndarray, price: float, kind: str, size: int, seed: int) -> Stream:
    """`topics` is a real change of what is asked, with the real answers;
    `decline` and `dearer` are simulated, as in experiment 39."""
    if kind == "topics":
        return make_stream(data, by_topic(rows, topics, seed), price, "steady", size)
    return make_stream(data, rows, price, kind, size)


def pareto(forget: float, bonus: float, ridge: float):
    return lambda k, size, n: Pareto(k, size, forget, bonus, ridge)


def learns_its_forgetting(bonus: float, ridge: float, fade: float):
    return lambda k, size, n: LearnsItsForgetting(k, size, bonus, ridge, fade)
