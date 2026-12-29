"""Choosing an AI model for each question: the world and the players.

A choice gives its *worth*: score minus `price` times its cost in dollars per 1000
calls. A learner sees only the worth of the model it chose. Scores, costs
and prompts are real; changes over time are simulated on top.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Hashable, Sequence

import numpy as np

from transintelligence.meta_intelligence import DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers
from transintelligence.prediction import Transition
from transintelligence.world_models import ContextForm

WARMUP = 50                        # random choices, the same for every player
PRICES = (0.005, 0.015, 0.05)      # what a dollar per 1000 calls is worth, in score
KINDS = ("steady", "decline", "dearer")


@dataclass(frozen=True)
class Stream:
    contexts: np.ndarray  # step x numbers
    worth: np.ndarray     # step x model


def load(path: str):
    data = np.load(path)
    return data["x"], data["score"], data["cost"]


def blocks(n_prompts: int, length: int, seed: int) -> list[np.ndarray]:
    """Prompts in random order, cut into streams that share none."""
    order = np.random.default_rng(seed).permutation(n_prompts)
    return [order[i:i + length] for i in range(0, n_prompts - length + 1, length)]


def make_stream(data, rows: np.ndarray, price: float, kind: str, size: int) -> Stream:
    """`decline`: in the middle third, the best single model answers as
    well as the weakest does. `dearer`: after the first third, it costs
    five times as much. Contexts are scaled by the warm-up prompts only."""
    x, score, cost = data[0][rows, :size], data[1][rows].copy(), data[2][rows].copy()
    n = len(rows)
    best, weakest = int((score - price * cost).mean(0).argmax()), int(score.mean(0).argmin())
    if kind == "decline":
        score[n // 3:2 * n // 3, best] = score[n // 3:2 * n // 3, weakest]
    elif kind == "dearer":
        cost[n // 3:, best] *= 5
    elif kind != "steady":
        raise ValueError(f"unknown kind {kind!r}")
    early = x[:WARMUP]
    return Stream(np.clip((x - early.mean(0)) / np.maximum(early.std(0), 1e-6), -5, 5), score - price * cost)


class LinUCB:
    """Discounted LinUCB (Russac et al., 2019) on all numbers. The noise is
    estimated, so that `bonus` means the same at any scale."""

    def __init__(self, n_models: int, size: int, discount: float, bonus: float, ridge: float) -> None:
        d = size + 1
        self.discount, self.bonus, self.ridge = discount, bonus, ridge * np.eye(d)
        self.v, self.v2, self.b = np.zeros((n_models, d, d)), np.zeros((n_models, d, d)), np.zeros((n_models, d))
        self.squares, self.weight = 0.0, 0.0

    def _estimate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.linalg.solve(self.v + self.ridge, np.broadcast_to(x, self.b.shape)[..., None])[..., 0]
        return (u * self.b).sum(1), np.sqrt(np.maximum(np.einsum("mi,mij,mj->m", u, self.v2 + self.ridge, u), 0.0))

    def choose(self, x: np.ndarray, step: int) -> int:
        mean, error = self._estimate(x)
        return int((mean + self.bonus * (self.squares / self.weight) ** 0.5 * error).argmax())

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        g = self.discount
        error = y - self._estimate(x)[0][model]
        self.squares, self.weight = g * self.squares + error ** 2, g * self.weight + 1.0
        if g < 1.0:
            self.v *= g
            self.v2 *= g * g
            self.b *= g
        square = np.outer(x, x)
        self.v[model] += square
        self.v2[model] += square
        self.b[model] += y * x


class Drifting:
    """The recommended manager, with a context of many numbers."""

    def __init__(self, n_models: int, size: int, useful_for: float, total_steps: int, **config) -> None:
        self.models = DriftingModelManager(ContextForm(size), DriftConfig(**config))
        self.actions = tuple(range(n_models))
        self.investigator = SelfModelInvestigator(ShortLivedAnswers(useful_for), lambda y: y, total_steps)
        self.probes = 0

    def choose(self, x: np.ndarray, step: int) -> int:
        state = tuple(x[1:].tolist())
        unknown = [a for a in self.actions if a not in self.models.known_actions()]
        if unknown:
            return unknown[0]
        probe = self.investigator.propose(state, self.models, self.actions, step)
        if probe is not None:
            self.probes += 1
            return probe.action
        return max(self.actions, key=lambda a: self.models.predict(state, a).mean)

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        self.models.observe(Transition(tuple(x[1:].tolist()), model, y, step))


class SeesEverything:
    """Ridge regression told every model's worth after each question: what
    these numbers can give at most, not a rival."""

    def __init__(self, n_models: int, size: int, ridge: float = 10.0) -> None:
        self.v, self.b, self.w = ridge * np.eye(size + 1), np.zeros((size + 1, n_models)), np.zeros((size + 1, n_models))

    def learn(self, x: np.ndarray, worth: np.ndarray, step: int) -> None:
        self.v += np.outer(x, x)
        self.b += np.outer(x, worth)
        if step % 10 == 0 or step < WARMUP:
            self.w = np.linalg.solve(self.v, self.b)


def play(make: Callable[[int, int, int], object], stream: Stream, seed: Hashable) -> float:
    """Mean worth per question after the warm-up. `make(n_models, size, steps)`."""
    n, k = stream.worth.shape
    rng = random.Random(f"{seed}/warm-up")
    player = make(k, stream.contexts.shape[1], n)
    contexts = np.hstack([np.ones((n, 1)), stream.contexts])
    centre, total, held = 0.0, 0.0, []
    for t in range(n):
        x = contexts[t]
        if t < WARMUP:
            a = rng.randrange(k)
            held.append((x, a, stream.worth[t, a]))
        else:
            if t == WARMUP:  # worth is learned relative to what random choices gave
                centre = float(np.mean([y for *_, y in held]))
                for i, (x0, a0, y0) in enumerate(held):
                    player.observe(x0, a0, float(y0) - centre, i)
            a = player.choose(x, t)
            total += stream.worth[t, a]
            player.observe(x, a, float(stream.worth[t, a]) - centre, t)
    return total / (n - WARMUP)


def references(stream: Stream) -> dict[str, float]:
    worth = stream.worth[WARMUP:]
    player, total = SeesEverything(stream.worth.shape[1], stream.contexts.shape[1]), 0.0
    for t, (c, w) in enumerate(zip(stream.contexts, stream.worth)):
        x = np.concatenate(([1.0], c))
        if t >= WARMUP:
            total += w[int((x @ player.w).argmax())]
        player.learn(x, w, t)
    return {"best_single": float(worth.mean(0).max()), "sees_everything": total / len(worth), "random": float(worth.mean())}


def linucb(discount: float, bonus: float, ridge: float):
    return lambda k, size, n: LinUCB(k, size, discount, bonus, ridge)


def drifting(useful_for: float, **config):
    return lambda k, size, n: Drifting(k, size, useful_for, n, **config)
