"""The methods of experiment 48. Those that learn a value per order see profits, scaled as in experiments 34 to 46."""
from __future__ import annotations

import math

import numpy as np

from experiments.exp42_authors_code.rivals import first_change, kl_gauss
from experiments.exp43_never_locked_out.run import PLAYERS
from experiments.exp48_fresh_food.data import WARMUP
from experiments.exp48_fresh_food.shop import GRID, profit, revealed
from transintelligence.domains.scaling import REFERENCE_OUTCOME_SD
from transintelligence.meta_intelligence import AdaptiveModelGovernor, DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers
from transintelligence.prediction import Transition
from transintelligence.world_models import ContextForm, FunctionalForm

K = len(GRID)


# -- rules of thumb ----------------------------------------------------

class Always:
    def __init__(self, quantity: float | None = None) -> None:
        self.quantity = quantity

    def begin(self, shops, r):
        self.q = np.quantile(shops.known, r, axis=1) if self.quantity is None else np.full(len(shops.n), self.quantity)

    def order(self):
        return self.q

    def learn(self, order, sold, out):
        pass


class Random(Always):
    def begin(self, shops, r):
        self.rng, self.n = np.random.default_rng(0), len(shops.n)

    def order(self):
        return GRID[self.rng.integers(K, size=self.n)]


def covering(sold: np.ndarray, out: np.ndarray, r: float, beyond: float) -> np.ndarray:
    """Per row, the smallest quantity that covered demand on a share r of days, by the Kaplan-Meier estimate, which allows
    for sold-out days. If they hide it, the largest sale times 1 + `beyond`."""
    n = sold.shape[1]
    first = np.lexsort((out, sold), axis=1)  # at a tie, days whose demand is known come first
    sold, out = np.take_along_axis(sold, first, 1), np.take_along_axis(out, first, 1)
    above = np.cumprod(np.where(out, 1.0, 1 - 1 / np.arange(n, 0, -1)), axis=1)  # share of days above each value
    enough = above <= 1 - r + 1e-9
    return np.where(enough.any(1), np.take_along_axis(sold, enough.argmax(1)[:, None], 1)[:, 0], sold[:, -1] * (1 + beyond))


class MovingQuantile:
    """The order that covered demand on a share r of the last `window` days."""

    def __init__(self, window: int, beyond: float) -> None:
        self.window, self.beyond = window, beyond

    def begin(self, shops, r):
        self.r, self.shops = r, shops
        self.sold, self.out = shops.known / self._factor(slice(0, WARMUP)), np.zeros(shops.known.shape, bool)

    def _factor(self, days):
        return 1.0

    def order(self):
        w = self.window
        return covering(self.sold[:, -w:], self.out[:, -w:], self.r, self.beyond) * self._factor(self.shops.today)

    def learn(self, order, sold, out):
        self.sold = np.column_stack([self.sold, np.nan_to_num(sold) / self._factor(self.shops.today - 1)])
        self.out = np.column_stack([self.out, out])


class Regression(MovingQuantile):
    """The same after taking out what price, weekday and holiday do to demand: one set of weights for all products, fitted
    on other stores (`fit`)."""

    def __init__(self, window: int, beyond: float, weights: np.ndarray) -> None:
        super().__init__(window, beyond)
        self.weights = np.asarray(weights)

    def _factor(self, days):
        s = self.shops
        return np.exp(np.nan_to_num(features(s.discount[:, days], s.weekday[:, days], s.holiday[:, days]) @ self.weights))


def features(discount, weekday, holiday) -> np.ndarray:
    """Centred on a Monday-free average so that no weight is an overall level: log price, six weekdays, holiday."""
    days = [np.where(weekday == k, 1.0, 0.0) - np.where(weekday == 6, 1.0, 0.0) for k in range(6)]
    return np.stack([np.log(np.clip(discount, 0.05, 1.5)), *days, np.asarray(holiday, float)], axis=-1)


def fit(series: list[dict], ridge: float = 10.0) -> np.ndarray:
    """How log demand departs from its mean over the seven days before, by how today departs from them."""
    X, y = [], []
    for s in series:
        x, d = features(s["discount"], s["weekday"], s["holiday"]), s["demand"] + 0.05
        mean = lambda a: np.lib.stride_tricks.sliding_window_view(a, 7, axis=0)[:-1].mean(-1)  # noqa: E731
        X.append(x[7:] - mean(x))
        y.append(np.log(d[7:] / mean(d)))
    X, y = np.vstack(X), np.concatenate(y)
    X, y = X - X.mean(0), y - y.mean()
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)


class Step:
    """More if it sold out, less if not; in balance when a share 1 - r of days sells out."""

    def __init__(self, size: float) -> None:
        self.size = size

    def begin(self, shops, r):
        self.r, self.q, self.recent = r, np.quantile(shops.known, r, axis=1), shops.known[:, -7:]

    def order(self):
        return self.q

    def learn(self, order, sold, out):
        self.q = np.maximum(self.q + self.size * self.recent.mean(1) * (self.r - ~out), 0.0)
        self.recent = np.column_stack([self.recent[:, 1:], np.nan_to_num(sold)])


# -- learners of a value per order, many series at once ------------------

class PerOrder:
    """Scales profits as `ScalingAdapter` does, from the warm-up, and shows the learner whatever `feedback` allows."""

    def __init__(self, feedback: str) -> None:
        self.feedback = feedback

    def begin(self, shops, r):
        self.r, self.days = r, shops.days
        y = profit(shops.known[:, :, None], GRID, r)
        self.centre = y.mean((1, 2))[:, None]
        self.scale = REFERENCE_OUTCOME_SD / np.maximum(y.std((1, 2)), 1e-9)[:, None]
        self.start(len(shops.n))
        for t in range(WARMUP):
            self.see(np.ones((len(y), K), bool), (y[:, t] - self.centre) * self.scale)

    def learn(self, order, sold, out):
        known, y = revealed(order, sold, out, self.r, self.feedback)
        self.see(known, np.where(known, (y - self.centre) * self.scale, 0.0))

    def order(self):
        return GRID[self.value().argmax(1)]


class LinUCB(PerOrder):
    """Discounted LinUCB of experiment 33 without a state, over whole days; with `window`, the sliding-window kind."""

    RIDGE = 0.1

    def __init__(self, feedback: str, discount: float, bonus: float, window: int | None = None) -> None:
        super().__init__(feedback)
        self.discount, self.bonus, self.window = discount, bonus, window

    def start(self, rows):
        self.n, self.y, self.m = (np.zeros((rows, K)) for _ in range(3))
        self.squares, self.weight = np.zeros(rows), np.zeros(rows)
        self.kept: list = []

    def see(self, known, y):
        g = self.discount
        errors = (np.where(known, y - self.y / (self.n + self.RIDGE), 0.0) ** 2).sum(1)
        self.squares, self.weight = g * self.squares + errors, g * self.weight + known.sum(1)
        self.n, self.y, self.m = g * self.n + known, g * self.y + y, g * g * self.m + known
        if self.window:
            self.kept.append((known, y, errors))
            if len(self.kept) > self.window:
                known, y, errors = self.kept.pop(0)
                self.n, self.y, self.m = self.n - known, self.y - y, self.m - known
                self.squares, self.weight = np.maximum(self.squares - errors, 1e-9), self.weight - known.sum(1)

    def value(self):
        noise = np.sqrt(self.squares / np.maximum(self.weight, 1e-9))[:, None]
        return self.y / (self.n + self.RIDGE) + self.bonus * noise * np.sqrt(self.m + self.RIDGE) / (self.n + self.RIDGE)


class FixedStep(PerOrder):
    """Model-free: each order's value moves a fixed share towards what was seen; now and then a neighbour of the best is tried."""

    def __init__(self, feedback: str, step: float, explore: float) -> None:
        super().__init__(feedback)
        self.step, self.explore = step, explore

    def start(self, rows):
        self.q, self.rng = np.zeros((rows, K)), np.random.default_rng(0)

    def see(self, known, y):
        self.q += np.where(known, self.step * (y - self.q), 0.0)

    def value(self):
        best = self.q.argmax(1)
        near = np.clip(best + self.rng.choice((-1, 1), len(best)), 0, K - 1)
        return np.eye(K)[np.where(self.rng.random(len(best)) < self.explore, near, best)]


# -- learners that take one series at a time -----------------------------

class OneByOne(PerOrder):
    """`make(days)` gives a learner with `pick() -> number of the order` and `see(own, numbers, profits, day)`."""

    def __init__(self, feedback: str, make) -> None:
        super().__init__(feedback)
        self.make = make

    def start(self, rows):
        self.learners, self.day, self.own = [self.make(self.days) for _ in range(rows)], 0, None

    def see(self, known, y):
        for i, learner in enumerate(self.learners):
            numbers = np.flatnonzero(known[i])
            if len(numbers):
                learner.see(None if self.own is None else int(self.own[i]), numbers.tolist(), y[i, numbers].tolist(), self.day)
        self.day += 1

    def learn(self, order, sold, out):
        self.own = np.where(np.isnan(order), -1, np.isclose(GRID, order[:, None]).argmax(1))
        super().learn(order, sold, out)

    def order(self):
        return GRID[[learner.pick() for learner in self.learners]]


class Dal:
    """DAL as in experiment 45, its threshold as the paper states it. Only the forced tries, always for the order made, reach the detector."""

    def __init__(self, bonus: float, explore: float, horizon: int) -> None:
        self.bonus, self.explore, self.horizon = bonus, explore, horizon
        self.t, self.restarts, self.forced = 0, 0, False
        self._restart()

    def _restart(self):
        self.began, self.restarts = self.t, self.restarts + 1
        self.n, self.total, self.history = np.zeros(K), np.zeros(K), [[] for _ in range(K)]
        rate = self.explore * math.sqrt(self.restarts * K) / (2 * math.sqrt(self.horizon) * math.log(self.horizon) ** 2)
        self.period = max(math.ceil(K / min(rate, 1.0)), K)

    def pick(self):
        turn = (self.t - self.began) % self.period
        self.forced = turn < K
        if self.forced:
            return turn
        if (self.n == 0).any():
            return int((self.n == 0).argmax())
        noise = 2 * math.sqrt(self.squares / self.free)  # the index assumes a standard deviation of a half
        return int((self.total / self.n + noise * np.sqrt(self.bonus * math.log(self.t - self.began + 1) / (2 * self.n))).argmax())

    def see(self, own, numbers, profits, day):
        if own is None:
            self.warm = getattr(self, "warm", []) + [profits]
            if len(self.warm) == WARMUP:
                y = np.array(self.warm)
                self.squares, self.free = max(((y - y.mean(0)) ** 2).sum(), 1e-9), (WARMUP - 1) * K
                self.n, self.total = np.full(K, float(WARMUP)), y.sum(0)
            return
        self.t += 1
        self.n[numbers] += 1
        self.total[numbers] += profits
        if self.forced:
            seen = self.history[own]
            seen.append(profits[numbers.index(own)] / (2 * math.sqrt(self.squares / self.free)))
            n = len(seen)
            if n > 1 and first_change(np.asarray(seen), kl_gauss, math.log(n ** 1.5 * math.sqrt(self.horizon)), 1) is not None:
                self._restart()


class Manager:
    """A model manager of ours behind the same interface. `floored` is experiment 43's, unchanged."""

    def __init__(self, models, investigator=None, state=None) -> None:
        self.models, self.investigator, self.state = models, investigator, state or (lambda day: 0.0)
        self.actions, self.day, self.probes = tuple(range(K)), 0, 0

    def pick(self):
        x = self.state(self.day)
        if not self.models.reliable() or len(self.models.known_actions()) < K:
            return K // 2
        probe = self.investigator.propose(x, self.models, self.actions, self.day) if self.investigator else None
        if probe is not None:
            self.probes += 1
            return probe.action
        worth = [self.models.predict(x, a).mean for a in self.actions]
        return worth.index(max(worth))

    def see(self, own, numbers, profits, day):
        x = self.state(day)
        for a, y in zip(numbers, profits):
            update = self.models.observe(Transition(x, a, y, day))
            if update is not None and update.changed and self.investigator:
                self.investigator.revised(self.models, self.actions, day)
        self.day = day + 1


def ours(name: str):
    player = PLAYERS[name]
    return lambda days: Manager(player.models(FunctionalForm.LINEAR), player.investigator(lambda y: y, days))


def governor(days: int) -> Manager:
    """Its models need a state that varies, or they cannot be fitted. This one alternates and means nothing."""
    return Manager(AdaptiveModelGovernor(), state=lambda day: 2.89 if day % 2 else -2.89)


class DetectAndRestart:
    """Algorithm 2 of Chen, Lyu, Yuan and Zhou (arXiv 2509.18709), for hidden demand, on the grid. It orders the largest quantity not yet ruled
    out, rules out those that covered demand too often, and starts again if the share of days covered has changed or
    nothing is left. `strict` scales its confidence widths; 1 is as stated, with the paper's delta set to 1 / T."""

    def __init__(self, strict: float) -> None:
        self.strict = strict

    def begin(self, shops, r):
        self.r, self.width = r, strict_width(self.strict, shops.days)
        rows = len(shops.n)
        self.covered = [[row <= GRID for row in s] for s in shops.known]
        self.left = np.ones((rows, K), bool)
        for i in range(rows):
            self._rule_out(i)

    def _rule_out(self, i):
        c = np.array(self.covered[i])
        self.left[i] &= c.mean(0) - self.r <= 2 * self.width / math.sqrt(len(c))
        if not self.left[i].any():
            self._restart(i)

    def _restart(self, i):
        self.covered[i], self.left[i] = [], True

    def order(self):
        return GRID[K - 1 - self.left[:, ::-1].argmax(1)]

    def learn(self, order, sold, out):
        for i in np.flatnonzero(~np.isnan(order)):
            top = int(np.isclose(GRID, order[i]).argmax())
            # Larger orders are out of the running and are never looked at again in this epoch.
            self.covered[i].append((sold[i] <= GRID) & ~(out[i] & (GRID >= order[i] * (1 - 1e-9))))
            n = len(self.covered[i])
            c = np.cumsum(np.array(self.covered[i])[:, :top + 1], 0, dtype=float)
            if n > 1:
                before = c[-2] / (n - 1)
                m = np.arange(n, 0, -1)
                since = (c[-1] - np.vstack([np.zeros(top + 1), c[:-1]])) / m[:, None]
                gap = np.abs(since - before).max(1)
                if (gap > 2 * self.width * (1 / math.sqrt(n - 1) + 1 / np.sqrt(m))).any():
                    self._restart(i)
                    continue
            self._rule_out(i)


def strict_width(strict: float, days: int) -> float:
    return strict * math.sqrt(math.log(2 * days ** 3))


# -- with price, weekday and holiday ---------------------------------------

class InContext(OneByOne):
    """`make(days, state)`, where state(day) is what is known on that morning, in units of its spread over development stores."""

    def __init__(self, feedback: str, make, spread: np.ndarray) -> None:
        super().__init__(feedback, make)
        self.spread = np.asarray(spread)

    def begin(self, shops, r):
        self.x = np.nan_to_num(features(shops.discount, shops.weekday, shops.holiday) / self.spread)
        super().begin(shops, r)

    def start(self, rows):
        state = lambda i: (lambda day: tuple(self.x[i, min(day, self.days - 1)].tolist()))  # noqa: E731
        self.learners, self.day, self.own = [self.make(self.days, state(i)) for i in range(rows)], 0, None


class ContextLinUCB:
    """Discounted LinUCB with that context, one model per order."""

    def __init__(self, state, discount: float, bonus: float, ridge: float) -> None:
        self.state, self.discount, self.bonus, self.day = state, discount, bonus, 0
        d = len(state(0)) + 1
        self.ridge = ridge * np.eye(d)
        self.v, self.v2, self.b, self.squares, self.weight = np.zeros((K, d, d)), np.zeros((K, d, d)), np.zeros((K, d)), 0.0, 0.0

    def _estimate(self, x):
        u = np.linalg.solve(self.v + self.ridge, np.broadcast_to(x, self.b.shape)[..., None])[..., 0]
        return (u * self.b).sum(1), np.sqrt(np.maximum(np.einsum("mi,mij,mj->m", u, self.v2 + self.ridge, u), 0.0))

    def pick(self):
        mean, error = self._estimate(np.array((1.0, *self.state(self.day))))
        return int((mean + self.bonus * math.sqrt(self.squares / self.weight) * error).argmax())

    def see(self, own, numbers, profits, day):
        x, g, y = np.array((1.0, *self.state(day))), self.discount, np.array(profits)
        errors = y - self._estimate(x)[0][numbers]
        self.squares, self.weight = g * self.squares + float(errors @ errors), g * self.weight + len(y)
        self.v, self.v2, self.b = g * self.v, g * g * self.v2, g * self.b
        square = np.outer(x, x)
        self.v[numbers] += square
        self.v2[numbers] += square
        self.b[numbers] += y[:, None] * x
        self.day = day + 1


def manager_in_context(days: int, state) -> Manager:
    """Experiment 39's configuration for many numbers."""
    models = DriftingModelManager(ContextForm(len(state(0))), DriftConfig(least_doubt=3e-4, prior_variance=1.0, own_memory=0.0))
    return Manager(models, SelfModelInvestigator(ShortLivedAnswers(20), lambda y: y, days), state)
