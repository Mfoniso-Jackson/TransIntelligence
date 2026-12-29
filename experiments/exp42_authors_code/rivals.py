"""Published rivals, in their authors' own code where there is any.

- GLR-klUCB: Besson, Kaufmann, Maillard and Seznec, JMLR 2022, from
  Besson's package SMPyBandits 0.9.7 (MIT). The policy files are used unmodified.
  Four things are passed in rather than left to the package:
  the confidence 1/sqrt(T) of the paper, because the function that would compute it
  returns a constant above 1; the exploration rate, for the same reason; and the variant that
  explores options in turn, as the paper does, because the random one never picks the last
  option; and the variance of Gaussian outcomes, because the index would receive its numerical tolerance (0.0001) in that place. The test is computed with numpy, for speed, and gives the same
  answers (tests/test_exp42_authors_code.py).
- The learner of ParetoBandit, from the package paretobandit 0.1.1 (Apache 2.0).
- DAL: Gerogiannis et al., 2025. No code was found, so this is a rebuild from the paper for
  options without a state. The exploration rate printed there,
  sqrt(k N) / (2 sqrt(T) log^2 T), means one round of forced tries every 25,000 steps
  at a horizon of 5000, so that the detector never has two samples to compare. Hence two versions: as printed, and with rate
  and threshold scaled by factors chosen in development. The second is DAL's idea, not its published settings.
- A running average, after experiment 41: the simplest rule that did well there.
"""
from __future__ import annotations

import importlib
import math
import sys
from functools import partial
from statistics import mean
from typing import Callable, Hashable, Sequence

import numpy as np

from experiments.exp34_expecting_drift.players import Player

PACKAGES: dict[str, str] = {}  # "smpybandits", "paretobandit", "libraries": where each was unpacked


def _module(name: str):
    folders = [f"{PACKAGES['smpybandits']}/SMPyBandits/Policies", PACKAGES["paretobandit"], PACKAGES["libraries"]]
    sys.path.extend(f for f in folders if f not in sys.path)
    return importlib.import_module(name)


class Scaled:
    """Lets a policy that maximises numbered options play in our loop. It waits for the
    warm-up, learns from it the scale of the outcomes, and replays it."""

    def __init__(self, make: Callable, scale: Callable, actions: Sequence[Hashable]) -> None:
        self.make, self.scale, self.actions = make, scale, tuple(actions)
        self.held: list[tuple[int, float]] = []
        self.policy = None

    def _begin(self, best_within) -> None:
        self.sign = best_within(1.0, 1.0)
        held = [(a, self.sign * y) for a, y in self.held]
        self.low, self.width = self.scale(held)
        self.policy = self.make(len(self.actions))
        for a, u in held:
            self.policy.learn(a, self._number(u))

    def _number(self, u: float) -> float:
        return (u - self.low) / self.width

    def choose(self, x: float, best_within) -> Hashable:
        if self.policy is None:
            self._begin(best_within)
        return self.actions[self.policy.pick()]

    def observe(self, x: float, action: Hashable, y: float) -> None:
        a = self.actions.index(action)
        if self.policy is None:
            self.held.append((a, y))
        else:
            self.policy.learn(a, self._number(self.sign * y))


def onto_unit(spread: float, held) -> tuple[float, float]:
    """`spread` standard deviations either side of the mean become 0 and 1.
    Outcomes that are right or wrong are 0 and 1 already."""
    values = [u for _, u in held]
    if len(set(values)) == 2:
        return min(values), max(values) - min(values)
    centre, sd = mean(values), max(float(np.std(values)), 1e-9)
    return centre - spread * sd, 2 * spread * sd


def onto_noise(held) -> tuple[float, float]:
    """Noise with a standard deviation of a half, the package's assumption for Gaussian outcomes."""
    by_option: dict[int, list[float]] = {}
    for a, u in held:
        by_option.setdefault(a, []).append(u)
    squares = sum(np.var(v) * len(v) for v in by_option.values())
    free = max(sum(len(v) - 1 for v in by_option.values()), 1)
    return 0.0, 2 * max(math.sqrt(squares / free), 1e-9)


def first_change(data: np.ndarray, kl: Callable, threshold: float, every: int) -> int | None:
    """The first tried split at which the likelihood ratio passes the threshold."""
    n = len(data)
    before = np.arange(0, n - 1, every) + 1
    if not len(before):
        return None
    sums = np.cumsum(data)
    overall, left = sums[-1] / n, sums[before - 1] / before
    right = (sums[-1] - sums[before - 1]) / (n - before)
    over = np.nonzero(before * kl(left, overall) + (n - before) * kl(right, overall) >= threshold)[0]
    return int(before[over[0]]) - 1 if len(over) else None


def kl_bernoulli(x, y):
    x, y = np.clip(x, 1e-10, 1 - 1e-10), np.clip(y, 1e-10, 1 - 1e-10)
    return x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))


def kl_gauss(x, y):
    return 2 * (x - y) ** 2  # for a standard deviation of a half


def authors_glr(gaussian: bool, bonus: float, explore: float, horizon: int, k: int):
    """The authors' policy, ready to play."""
    glr, index, kullback = _module("GLR_UCB"), _module("klUCB_forGLR"), _module("kullback")
    base = glr.OurGaussianGLR_IndexPolicy_WithDeterministicExploration if gaussian else glr.BernoulliGLR_IndexPolicy_WithDeterministicExploration
    kl = kl_gauss if gaussian else kl_bernoulli

    class Policy(base):
        def detect_change(self, arm, verbose=False):
            data = np.asarray(self.all_rewards[arm])
            s = first_change(data, kl, self.compute_threshold_h(len(data)), self.lazy_try_value_s_only_x_steps)
            return (False, None) if s is None else (True, s + 1 if self.use_localization else None)

        def pick(self) -> int:
            return int(self.choice())

        def learn(self, arm: int, reward: float) -> None:
            self.getReward(arm, reward if gaussian else min(max(reward, 0.0), 1.0))

    def klucb_gauss(x, d, precision):
        return kullback.klucbGauss(x, d, 0.25, precision)

    class Index(index.klUCB_forGLR):
        def __init__(self, arms: int, **kept) -> None:
            super().__init__(arms, c=bonus, klucb=klucb_gauss if gaussian else kullback.klucbBern, **kept)

    policy = Policy(k, policy=Index, horizon=horizon, delta=1 / math.sqrt(horizon),
                    alpha0=min(explore * math.sqrt(k * math.log(horizon) / horizon), 1.0))
    policy.startGame()
    return policy


class Dal:
    """Detection augmented learning, algorithms 1 and 2 of the paper. The inner bandit is
    UCB for Gaussian outcomes. Only forced tries reach the detector; a change
    in any option restarts everything."""

    def __init__(self, bonus: float, explore: float, strict: float, horizon: int, k: int) -> None:
        self.bonus, self.explore, self.strict, self.horizon, self.k = bonus, explore, strict, horizon, k
        self.t, self.restarts, self.forced = 0, 0, False
        self._restart()

    def _restart(self) -> None:
        self.began, self.restarts = self.t, self.restarts + 1
        self.n, self.total = np.zeros(self.k), np.zeros(self.k)
        self.history: list[list[float]] = [[] for _ in range(self.k)]
        rate = self.explore * math.sqrt(self.restarts * self.k) / (2 * math.sqrt(self.horizon) * math.log(self.horizon) ** 2)
        self.period = max(math.ceil(self.k / min(rate, 1.0)), self.k)

    def pick(self) -> int:
        turn = (self.t - self.began) % self.period
        self.forced = turn < self.k
        if self.forced:
            return turn
        if (self.n == 0).any():
            return int((self.n == 0).argmax())
        return int((self.total / self.n + np.sqrt(self.bonus * math.log(self.t - self.began + 1) / (2 * self.n))).argmax())

    def learn(self, arm: int, reward: float) -> None:
        self.t += 1
        self.n[arm] += 1
        self.total[arm] += reward
        if self.forced:
            seen = self.history[arm]
            seen.append(reward)
            n = len(seen)
            limit = self.strict * (6 * math.log(1 + math.log(n)) + 2.5 * math.log(4 * n ** 1.5 * self.horizon) + 11)
            if n > 1 and first_change(np.asarray(seen), kl_gauss, limit, 1) is not None:
                self._restart()


class RunningAverage:
    """The option with the best mean so far, forgetting as time passes. It never tries another on purpose."""

    def __init__(self, fade: float, k: int) -> None:
        self.fade, self.total, self.weight = fade, np.zeros(k), np.zeros(k)

    def pick(self) -> int:
        return int((self.total / np.maximum(self.weight, 1e-300)).argmax())

    def learn(self, arm: int, reward: float) -> None:
        self.total *= self.fade
        self.weight *= self.fade
        self.total[arm] += reward
        self.weight[arm] += 1.0


def _player(make: Callable, scale: Callable) -> Player:
    return Player(bandit=lambda actions: Scaled(make, scale, actions))


def glr_bernoulli(spread: float, bonus: float, explore: float, horizon: int) -> Player:
    return _player(partial(authors_glr, False, bonus, explore, horizon), partial(onto_unit, spread))


def glr_gauss(bonus: float, explore: float, horizon: int) -> Player:
    return _player(partial(authors_glr, True, bonus, explore, horizon), onto_noise)


def dal(bonus: float, explore: float, strict: float, horizon: int) -> Player:
    return _player(partial(Dal, bonus, explore, strict, horizon), onto_noise)


def running_average(fade: float) -> Player:
    return _player(partial(RunningAverage, fade), onto_noise)


class AuthorsPareto:
    """ParetoBandit's own learner behind experiment 40's interface."""

    def __init__(self, k: int, size: int, forget: float, bonus: float, ridge: float) -> None:
        self.names = [str(a) for a in range(k)]
        self.policy = _module("pareto_bandit.policy").DisjointLinUCBPolicy(
            self.names, dim=size + 1, alpha=bonus, init_lambda=ridge, forgetting_factor=forget, seed=0)

    def choose(self, x: np.ndarray, step: int) -> int:
        return int(self.policy.select_arm(x)[0])

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        self.policy.mark_selected(self.names[model])
        self.policy.update(self.names[model], x, y, advance_time=False)
