"""What plays in experiment 36.

The assembled agent, the agent with one part removed at a time, and
outside methods. All see the same readings and know the same rewards.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Hashable, Sequence

from environments.domains.lasting import SOURCES, LastingWorld
from experiments.exp33_transfer.linucb import DiscountedLinUCB
from transintelligence.agents import (
    ActionValidator, AdaptiveAgent, Finding, GuardedExecutor, Probe, ReasoningContext, RefittingModelManager,
)
from transintelligence.core.relationships import Relationship
from transintelligence.core.states import State
from transintelligence.epistemic import Confidence, CounterEvidence, Evidence, Source
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, BeliefMonitor, DriftConfig, DriftingModelManager, GovernorConfig, PlannedInvestigator, PredictedWorth,
    SelfModelInvestigator, ShortLivedAnswers,
)
from transintelligence.planning import LookaheadValues
from transintelligence.prediction import Prediction
from transintelligence.reasoning.causal import fisher_z_independence_test, ordinary_least_squares, partial_correlation

WARMUP = 100      # steps of random actions, not scored
WINDOW = 150      # steps per structural inference, as in experiment 23
ALPHA = 0.001     # likewise
KEY = "target.level"


class DriverInference:
    """Experiment 23's: which source pushes the target? One belief per
    source, for or against which each window of data counts. Here a
    source's weight is measured against the target's own, since the two
    enter the outcome together."""

    name = "driver_inference"

    def __init__(self) -> None:
        self.beliefs = BeliefMonitor(recent=2)
        self.weights: dict[str, float] = {}
        self.source = Source("partial correlation on own observations", reliability=1.0)
        for s in SOURCES:
            self.beliefs.form(s, f"{s} pushes the target", 0, self.source, prior=0.2)

    def applicable(self, context: ReasoningContext) -> bool:
        return bool(context.recalled)

    def run(self, context: ReasoningContext) -> Finding | None:
        states, data, actions = context.history.states, {n: [] for n in ("next", "target", *SOURCES)}, []
        for d in context.recalled:
            now, after = states[d.time], states[d.time + 1]
            if any(f"{s}.level" not in now.metadata["observed"] for s in SOURCES):
                continue  # a carried-forward value is not evidence
            data["next"].append(after.values[KEY])
            data["target"].append(now.values[KEY])
            for s in SOURCES:
                data[s].append(now.values[f"{s}.level"])
            actions.append(d.action)
        n, taken = len(actions), sorted(set(actions))[1:]
        for a in taken:
            data[f"action={a}"] = [float(x == a) for x in actions]
        controls = {"target", *(f"action={a}" for a in taken)}
        if n < len(controls) + 30:
            return None
        time = context.recalled[-1].time
        for s in SOURCES:
            others = controls | (set(SOURCES) - {s})
            r = partial_correlation(data, "next", s, others)
            kind = CounterEvidence if fisher_z_independence_test(r, n, len(others), ALPHA) else Evidence
            self.beliefs.update(s, kind(f"partial correlation {r:.2f}, n={n}", self.source, confidence=Confidence(0.95)), time)
            columns = ["target", *sorted(others - {"target"})]
            fit = ordinary_least_squares([[1.0, data[s][i], *(data[c][i] for c in columns)] for i in range(n)], data["next"])
            self.weights[s] = fit[1] / max(fit[2], 0.3)
        best = self.driver()
        if best is None:
            return Finding(self.name, None, 0.0, "no source credibly pushes the target")
        confidence = self.beliefs.get(best).confidence
        return Finding(self.name, Relationship(best, "target", "pushes", self.weights[best], confidence), confidence)

    def driver(self) -> str | None:
        best = max(SOURCES, key=lambda s: self.beliefs.get(s).confidence)
        return best if self.beliefs.get(best).confidence > 0.5 else None

    def push(self, state: State) -> float:
        driver = self.driver()
        return self.weights[driver] * state.values.get(f"{driver}.level", 0.0) if driver else 0.0


def recall_window(state: State, memory: Any) -> tuple:
    decisions = memory.retrieve("decision")
    return tuple(r.content for r in decisions[-WINDOW:]) if decisions and len(decisions) % WINDOW == 0 else ()


@dataclass(frozen=True)
class Parts:
    """An `AdaptiveAgent`, by what it is made of."""

    models: str = "drifting"       # "drifting" | "steady" (the same, told nothing changes) | "governor" | "window"
    window: int = 300              # for "window"
    structure: str = "inferred"    # "inferred" | "none" | "told"
    horizon: int = 8               # 1: greedy
    useful_for: float | None = 20  # None: never probes
    least_doubt: float = 3e-3
    explore: float = 0.0           # share of random actions


FULL = Parts()


class SometimesRandom:
    """Random actions during the warm-up and for a share of steps after
    it; otherwise asks `inner`, if there is one."""

    def __init__(self, inner, share: float, rng: random.Random) -> None:
        self.inner, self.share, self.rng = inner, share, rng

    def propose(self, state, models, actions: Sequence[Hashable], time: int) -> Probe | None:
        if time < WARMUP or self.share and self.rng.random() < self.share:
            return Probe(self.rng.choice(actions), "random")
        return self.inner.propose(state, models, actions, time) if self.inner is not None else None

    def observe(self, prediction, transition) -> None:
        if self.inner is not None:
            self.inner.observe(prediction, transition)

    def revised(self, models, actions, time: int) -> None:
        if self.inner is not None:
            self.inner.revised(models, actions, time)


def build(parts: Parts, world: LastingWorld, seed: int) -> AdaptiveAgent:
    inference = DriverInference()

    def encode(state: State) -> float:
        level = state.values[KEY]
        if parts.structure == "inferred":
            return level + inference.push(state)
        if parts.structure == "told":
            return level + world.coupling * state.values.get(f"{world.driver(world.step_index)}.level", 0.0)
        return level

    if parts.models == "drifting":
        models = DriftingModelManager(config=DriftConfig(least_doubt=parts.least_doubt))
    elif parts.models == "steady":
        models = DriftingModelManager(config=DriftConfig(rates=(0.0,), least_doubt=0.0))
    elif parts.models == "governor":
        models = AdaptiveModelGovernor(config=GovernorConfig())
    else:
        models = RefittingModelManager(window=parts.window)
    values = LookaheadValues(world.reward, parts.horizon, world.low, world.high)
    rng, investigator = random.Random(f"{seed}/policy"), None
    if parts.useful_for is not None:
        investigator = PlannedInvestigator(SelfModelInvestigator(
            ShortLivedAnswers(parts.useful_for), lambda worth: worth, world.n_steps), values)
    return AdaptiveAgent(
        actions=world.actions, encoder=encode, score_fn=lambda level: level, models=models, values=values,
        executor=GuardedExecutor(world.act, ActionValidator(frozenset(world.actions))), investigator=SometimesRandom(investigator, parts.explore, rng),
        reasoners=(inference,) if parts.structure == "inferred" else (),
        recall=recall_window if parts.structure == "inferred" else None, rng=rng)


# -- outside methods ---------------------------------------------------

class PricedLinUCB(DiscountedLinUCB):
    """Discounted LinUCB, told what each action pays. Looks one step ahead."""

    def __init__(self, world: LastingWorld, discount: float, bonus: float) -> None:
        super().__init__(world.actions, discount, bonus)
        self.reward = world.reward

    def act(self, x: float, step: int) -> Hashable:
        noise = math.sqrt(self.squares / self.weight) if self.weight else 1.0

        def value(a: Hashable) -> float:
            mean, error = self._estimate(a, x)
            w = self.bonus * noise * error
            ends = [mean - w, mean + w] + ([0.0] if mean - w < 0.0 < mean + w else [])  # rewards peak at an end or at 0
            return max(self.reward(a, y) for y in ends)

        return max(self.actions, key=value)

    def learn(self, x: float, action: Hashable, y: float, reward: float, step: int) -> None:
        self.observe(x, action, y)


class Everything:
    """The simple alternative to working out what matters: each action's
    outcome is regressed on every reading, by discounted recursive least
    squares. It plans ahead exactly as the agent does, and is optimistic by
    `bonus` standard errors, as LinUCB is."""

    revised = True

    def __init__(self, world: LastingWorld, discount: float, bonus: float) -> None:
        self.world, self.discount, self.bonus = world, discount, bonus
        self.values = LookaheadValues(world.reward, 8, world.low, world.high)
        self.mean = {a: [0.0] * 5 for a in world.actions}
        self.cov = {a: [[10.0 * (i == j) for j in range(5)] for i in range(5)] for a in world.actions}
        self.tried = dict.fromkeys(world.actions, 0)
        self.squares, self.weight = 1.0, 1.0
        self.sources = (0.0, 0.0, 0.0)  # as last read
        self.step = 0

    def read(self, readings) -> None:
        fresh = {o.entity_id: o.value for o in readings}
        self.sources = tuple(fresh.get(s, old) for s, old in zip(SOURCES, self.sources))

    def _predict(self, features: tuple[float, ...], action: Hashable) -> Prediction:
        cov = self.cov[action]
        mean = sum(m * f for m, f in zip(self.mean[action], features))
        spread = sum(f * sum(c * g for c, g in zip(row, features)) for f, row in zip(features, cov))
        spread = min(max(spread, 0.0) / self.discount ** (self.step - self.tried[action]), 100.0)
        noise = self.squares / self.weight
        return Prediction(action, mean, math.sqrt(noise), math.sqrt(noise * spread))

    def predict(self, x: float, action: Hashable) -> Prediction:
        """For steps still to come, whose readings are unknown: zero on average."""
        return self._predict((1.0, x, 0.0, 0.0, 0.0), action)

    def act(self, x: float, step: int) -> Hashable:
        self.step = step
        self.values.prepare(self, self.world.actions, step)
        now = PredictedWorth(_Now(self, (1.0, x, *self.sources)), self.values)
        worths = {a: now.predict(x, a) for a in self.world.actions}
        return max(worths, key=lambda a: worths[a].mean + self.bonus * worths[a].epistemic_sigma)

    def learn(self, x: float, action: Hashable, y: float, reward: float, step: int) -> None:
        f, g = (1.0, x, *self.sources), self.discount
        old = self.cov[action]
        # Forgetting without limit would make an untried action's covariance explode.
        grow = max(min(g ** (self.tried[action] - step), 1e3 / max(old[i][i] for i in range(5))), 1.0)
        cov = [[c * grow for c in row] for row in old]
        gain = [sum(c * v for c, v in zip(row, f)) for row in cov]
        total = 1.0 + sum(k * v for k, v in zip(gain, f))
        error = y - sum(m * v for m, v in zip(self.mean[action], f))
        self.mean[action] = [m + k * error / total for m, k in zip(self.mean[action], gain)]
        self.cov[action] = [[c - ki * kj / total for c, kj in zip(row, gain)] for row, ki in zip(cov, gain)]
        self.tried[action] = step
        self.squares, self.weight = g * self.squares + error ** 2 / total, g * self.weight + 1.0


@dataclass(frozen=True)
class _Now:
    """`Everything`'s predictions with this step's readings filled in."""

    models: Everything
    features: tuple[float, ...]

    def predict(self, x: float, action: Hashable) -> Prediction:
        return self.models._predict(self.features, action)


class QLearner:
    """Q-learning (Watkins, 1989) on a grid of states, with a constant
    learning rate, so that it can follow change."""

    def __init__(self, world: LastingWorld, rate: float, explore: float, seed: int, cells: int = 16, discount: float = 0.9) -> None:
        self.actions, self.rate, self.explore, self.discount = world.actions, rate, explore, discount
        self.low, self.width, self.cells = world.low, (world.high - world.low) / cells, cells
        self.q = [dict.fromkeys(world.actions, 0.0) for _ in range(cells)]
        self.rng = random.Random(f"{seed}/q")

    def _cell(self, x: float) -> dict:
        return self.q[min(max(int((x - self.low) / self.width), 0), self.cells - 1)]

    def act(self, x: float, step: int) -> Hashable:
        cell = self._cell(x)
        return self.rng.choice(self.actions) if self.rng.random() < self.explore else max(cell, key=cell.get)

    def learn(self, x: float, action: Hashable, y: float, reward: float, step: int) -> None:
        cell = self._cell(x)
        cell[action] += self.rate * (reward + self.discount * max(self._cell(y).values()) - cell[action])


class Truth:
    """Knows everything about the present: what every action does now and
    what pushes the state. Does not know the future."""

    def __init__(self, world: LastingWorld) -> None:
        self.world, self.values = world, LookaheadValues(world.reward, 8, world.low, world.high)

    def predict(self, x: float, action: Hashable) -> Prediction:
        return Prediction(action, self.world.effect(x, action), 0.5)

    def act(self, x: float, step: int) -> Hashable:
        self.values.prepare(self, self.world.actions, step)
        pushed = x + self.world.push()
        return max(self.world.actions, key=lambda a: self.values.worth(self.predict(pushed, a)))

    def learn(self, *_) -> None:
        pass


class Random:
    def __init__(self, world: LastingWorld, seed: int) -> None:
        self.actions, self.rng = world.actions, random.Random(f"{seed}/random")

    def act(self, x: float, step: int) -> Hashable:
        return self.rng.choice(self.actions)

    def learn(self, *_) -> None:
        pass


@dataclass(frozen=True)
class Outside:
    kind: str  # "everything" | "linucb" | "q" | "truth" | "random"
    settings: tuple = ()


def _outside(player: Outside, world: LastingWorld, seed: int):
    if player.kind == "everything":
        return Everything(world, *player.settings)
    if player.kind == "linucb":
        return PricedLinUCB(world, *player.settings)
    if player.kind == "q":
        return QLearner(world, *player.settings, seed)
    return Truth(world) if player.kind == "truth" else Random(world, seed)


def play(player: Parts | Outside, world: str, kind: str, seed: int, n_steps: int) -> dict[str, float]:
    here, rng = LastingWorld(world, kind, n_steps, seed), random.Random(f"{seed}/policy")
    result = {"reward": 0.0, "probes": 0.0}
    if isinstance(player, Outside):
        method = _outside(player, here, seed)
        for step in range(n_steps):
            x = here.state
            if isinstance(method, Everything):
                method.read(here.observe())
            action = rng.choice(here.actions) if step < WARMUP else method.act(x, step)
            here.act(action)
            reward = here.reward(action, here.state)
            method.learn(x, action, here.state, reward, step)
            result["reward"] += reward * (step >= WARMUP)
        return result
    agent, pending = build(player, here, seed), None
    pushes_right = 0
    for step in range(n_steps):
        readings = here.observe()
        if pending is not None:  # this reading is the last decision's outcome
            agent.receive_feedback(pending, readings[0].value)
        pushes_right += step >= WARMUP and _believed(agent) == here.driver(step)
        decision = agent.step(readings).decision
        pending = decision.id
        if step >= WARMUP:
            result["reward"] += here.reward(decision.action, here.state)
            result["probes"] += decision.kind == "investigate"
    if player.structure == "inferred":
        result["driver_right"] = pushes_right / (n_steps - WARMUP)
    return result


def _believed(agent: AdaptiveAgent) -> str | None:
    return agent.reasoners[0].driver() if agent.reasoners else None
