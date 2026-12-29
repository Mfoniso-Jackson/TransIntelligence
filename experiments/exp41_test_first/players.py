"""Test the models first: the world, its bill, and who plays.

Before a stream starts, a player may have every model answer the same `m`
sample questions. The bill (price x cost of all those calls) is taken off its
worth. The sample's answers serve nobody, and cost nothing but money.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Hashable, Sequence

import numpy as np

from experiments.exp39_routing_models.routing import WARMUP, Drifting
from experiments.exp40_tougher_rivals.rivals import LearnsItsForgetting, by_topic

SAMPLE, LENGTH = 300, 3000  # questions kept aside for samples, and in the stream proper
KINDS = ("steady", "topics", "decline", "dearer")


@dataclass(frozen=True)
class World:
    sample_x: np.ndarray
    sample_worth: np.ndarray
    sample_bill: np.ndarray  # per question, for asking every model
    x: np.ndarray
    worth: np.ndarray
    bill: np.ndarray         # question x model: price x cost


def make_world(data, topics: Sequence[str], rows: np.ndarray, price: float, kind: str, size: int, seed: int, models: np.ndarray | None = None) -> World:
    """Changes as in experiments 39 and 40. The sample is from before any change."""
    sample, rows = rows[:SAMPLE], rows[SAMPLE:SAMPLE + LENGTH]
    if kind == "topics":
        rows = by_topic(rows, topics, seed)
    models = np.arange(data[1].shape[1]) if models is None else models
    score, cost = data[1][rows][:, models].copy(), data[2][rows][:, models].copy()
    n, (best, weakest) = len(rows), (int((score - price * cost).mean(0).argmax()), int(score.mean(0).argmin()))
    if kind == "decline":
        score[n // 3:2 * n // 3, best] = score[n // 3:2 * n // 3, weakest]
    elif kind == "dearer":
        cost[n // 3:, best] *= 5
    elif kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    sample_cost = data[2][sample][:, models]
    return World(data[0][sample, :size], data[1][sample][:, models] - price * sample_cost, price * sample_cost.sum(1),
                 data[0][rows, :size], score - price * cost, price * cost)


class Commit:
    """The best model on the sample, for good."""

    def __init__(self, k: int, size: int, n: int) -> None:
        self.model = 0

    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        self.model = int(worth.mean(0).argmax())

    def choose(self, x: np.ndarray, step: int) -> int:
        return self.model

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        pass


class Fixed(Commit):
    """A router trained on the sample and never again: ridge regression."""

    def __init__(self, k: int, size: int, n: int, ridge: float) -> None:
        self.ridge = ridge

    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        z = x[:, 1:] - x[:, 1:].mean(0)
        slope = np.linalg.solve(z.T @ z + self.ridge * np.eye(z.shape[1]), z.T @ worth)
        self.w = np.vstack([worth.mean(0) - x[:, 1:].mean(0) @ slope, slope])

    def choose(self, x: np.ndarray, step: int) -> int:
        return int((x @ self.w).argmax())


class Retest(Commit):
    """Commits, but asks every model again for `again` questions in a row every
    `every` questions, and pays for it. Older samples count for `keep` as much each time."""

    def __init__(self, k: int, size: int, n: int, every: int, again: int, keep: float) -> None:
        self.every, self.again, self.keep = every, again, keep

    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        self.total, self.weight = worth.sum(0), float(len(worth))
        self.model = int(self.total.argmax())

    def wants_all(self, step: int) -> bool:
        return step >= self.every and step % self.every < self.again

    def observe_all(self, worth: np.ndarray, step: int) -> None:
        if step % self.every == 0:
            self.total, self.weight = self.keep * self.total, self.keep * self.weight
        self.total, self.weight = self.total + worth, self.weight + 1
        if step % self.every == self.again - 1:
            self.model = int(self.total.argmax())


class StartedDrifting(Drifting):
    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        for xi, w in zip(x, worth):
            for a, y in enumerate(w):
                self.observe(xi, a, float(y), 0)


class StartedLearns(LearnsItsForgetting):
    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        g, self.g = self.g, np.ones_like(self.g)  # one sample, all of the same age
        for xi, w in zip(x, worth):
            for a, y in enumerate(w):
                self.observe(xi, a, float(y), 0)
        self.g = g


def play(make: Callable[[int, int, int], object], m: int, world: World, seed: Hashable) -> float:
    """Mean worth per question, all bills paid. With m = 0 the first
    `WARMUP` models are random, as in experiments 39 and 40, and count."""
    n, k = world.worth.shape
    player = make(k, world.x.shape[1], n)
    early = world.sample_x[:m] if m else world.x[:WARMUP]
    middle, width = early.mean(0), np.maximum(early.std(0), 1e-6)

    def scaled(x: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(x), 1)), np.clip((x - middle) / width, -5, 5)])

    contexts, total, held, first = scaled(world.x), 0.0, [], 0
    if m:
        centre = float(world.sample_worth[:m].mean())
        player.start(scaled(world.sample_x[:m]), world.sample_worth[:m] - centre)
        total -= float(world.sample_bill[:m].sum())
    else:
        rng, first = random.Random(f"{seed}/warm-up"), WARMUP
        held = [(t, rng.randrange(k)) for t in range(WARMUP)]
        centre = float(np.mean([world.worth[t, a] for t, a in held]))
        for t, a in held:
            total += world.worth[t, a]
            player.observe(contexts[t], a, float(world.worth[t, a]) - centre, t)
    wants_all = getattr(player, "wants_all", lambda step: False)
    for t in range(first, n):
        a = player.choose(contexts[t], t)
        total += world.worth[t, a]
        if wants_all(t):
            total -= float(world.bill[t].sum() - world.bill[t, a])
            player.observe_all(world.worth[t] - centre, t)
        else:
            player.observe(contexts[t], a, float(world.worth[t, a]) - centre, t)
    return total / n


def references(world: World) -> dict[str, float]:
    return {"best_single": float(world.worth.mean(0).max()), "random": float(world.worth.mean())}


def fixed(ridge: float):
    return lambda k, size, n: Fixed(k, size, n, ridge)


def retest(every: int, again: int, keep: float):
    return lambda k, size, n: Retest(k, size, n, every, again, keep)


def manager(useful_for: float, **config):
    return lambda k, size, n: StartedDrifting(k, size, useful_for, n, **config)


def learns(bonus: float, ridge: float, fade: float):
    return lambda k, size, n: StartedLearns(k, size, bonus, ridge, fade)
