"""`DriftingModelManager`: expects its answers to go out of date
(docs/phase10-transfer.md).

The governors look for separate, sudden changes and otherwise trust all
their data equally. Where the world changes a little all the time, that
is the wrong thing to expect (experiment 33). Here each action's model is
a Kalman filter whose coefficients wander, so old outcomes count for less
and an answer grows less certain for as long as it is not checked.

How fast they wander is learned. Every action runs one filter for each of
several rates, from none to very fast. The rate that has predicted best
serves: judged by all actions over a long time, and by the action's own
last few outcomes. After a sudden change the fast filters are briefly the
best predictors, so no separate change detector is needed.

The evidence for a rate comes from the actions being taken. An agent whose
favourite action holds steady can conclude that nothing changes, and stop
checking the others for good. `least_doubt` prevents that: it adds to the
uncertainty of unchecked answers, whatever rate is believed, and leaves
the answers themselves alone.

`outlier_limit` caps what one outcome can teach, for noise with a long tail
such as response times (experiment 38). Not for right-or-wrong outcomes:
rare successes would look like outliers. It does not limit an outlier's say
in which rate serves, since large errors are also how a real change shows;
`worst_surprise` limits that, separately and more loosely.

With a `ContextForm` the state is a tuple of numbers (experiment 39). The
prior then does the work of early data, so one outcome makes an action known.

The parts are established: dynamic linear models with several candidate
settings (Harrison and Stevens, 1976; Raftery, Karny and Ettler, 2010).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from operator import mul
from typing import Hashable

from transintelligence.agents.interfaces import ModelUpdate
from transintelligence.prediction import Prediction, Transition
from transintelligence.world_models import ContextForm, FunctionalForm
from .controller import AnswerSource
from .interfaces import RevisionAction
from .self_model import SelfAssessment, SelfModel, SelfReporting


@dataclass(frozen=True)
class DriftConfig:
    """Rates are the variance an action's effect gains per step, as a
    share of the noise variance."""

    rates: tuple[float, ...] = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.5)
    long_memory: float = 0.998     # per outcome, for scores shared by all actions and for the noise
    shared_weight: float = 0.04    # of those scores, against the action's own recent ones
    own_memory: float = 0.7        # per outcome of the action; 0 judges by the shared scores alone
    state_variance: float = 8.35   # typical, so that slopes wander in proportion
    prior_variance: float = 90.0   # of an effect, before any data
    least_doubt: float = 3e-3      # rate at which answers are at least assumed to go stale while unchecked
    late_limit: int = 100          # outcomes per action that a late one may arrive behind; later still, it is ignored
    worst_surprise: float = 25.0   # squared error, in predicted variances, beyond which more does not count
    outlier_limit: float | None = None  # predicted standard deviations beyond which an error teaches no more; None: no limit


class _Filter:
    """A Kalman filter for one action at one rate. Variances are in units
    of the noise variance."""

    __slots__ = ("mean", "cov", "time", "drift")

    def __init__(self, p: int, rate: float, config: DriftConfig) -> None:
        self.mean = [0.0] * p
        self.cov = [[(config.prior_variance / (1 if i == 0 else 9) if i == j else 0.0) for j in range(p)] for i in range(p)]
        self.time = 0
        # The effect and the slope wander; any curvature stays as learned.
        self.drift = [rate, rate / config.state_variance] + [0.0] * (p - 2)

    def predict(self, x: tuple[float, ...], time: int) -> tuple[float, float]:
        """Mean, and variance from not knowing the coefficients."""
        elapsed = max(time - self.time, 0)
        mean = variance = 0.0
        if len(x) == 2:  # written out: this runs for every action at every step
            one, s = x
            (a, b), (c, d) = self.cov
            variance += one * (one * elapsed * self.drift[0] + (a * one + b * s))
            variance += s * (s * elapsed * self.drift[1] + (c * one + d * s))
            return self.mean[0] * one + self.mean[1] * s, max(variance, 0.0)
        for i, xi in enumerate(x):
            row = self.cov[i]
            mean += self.mean[i] * xi
            variance += xi * (xi * elapsed * self.drift[i] + sum(c * xj for c, xj in zip(row, x)))
        return mean, max(variance, 0.0)

    def update(self, x: tuple[float, ...], y: float, time: int, limit: float = math.inf) -> None:
        """`limit` caps the error, per square root of its predicted variance."""
        elapsed = max(time - self.time, 0)
        self.time = max(time, self.time)
        cov = [list(row) for row in self.cov]  # never changed in place, so that it can be gone back to
        for i, d in enumerate(self.drift):
            cov[i][i] += elapsed * d
        gain = [sum(c * xj for c, xj in zip(row, x)) for row in cov]
        total = 1.0 + sum(g * xi for g, xi in zip(gain, x))
        error = y - sum(m * xi for m, xi in zip(self.mean, x))
        most = limit * math.sqrt(total)
        error = max(-most, min(error, most))
        self.mean = [m + g * error / total for m, g in zip(self.mean, gain)]
        self.cov = [[c - gi * gj / total for c, gj in zip(row, gain)] for row, gi in zip(cov, gain)]


_dot = getattr(math, "sumprod", None) or (lambda a, b: sum(map(mul, a, b)))  # sumprod: Python 3.12


class _ContextFilter(_Filter):
    """The same for many numbers, of which every one's effect wanders."""

    __slots__ = ()

    def __init__(self, p: int, rate: float, config: DriftConfig) -> None:
        super().__init__(p, rate, config)
        self.drift = [rate] + [rate / config.state_variance] * (p - 1)

    def predict(self, x: tuple[float, ...], time: int) -> tuple[float, float]:
        elapsed = max(time - self.time, 0)
        variance = _dot(x, [_dot(row, x) for row in self.cov])
        if elapsed and self.drift[0]:
            variance += elapsed * (self.drift[0] + self.drift[1] * (_dot(x, x) - 1.0))
        return _dot(self.mean, x), max(variance, 0.0)

    def update(self, x: tuple[float, ...], y: float, time: int, limit: float = math.inf) -> None:
        elapsed = max(time - self.time, 0)
        self.time = max(time, self.time)
        cov = self.cov
        if elapsed and self.drift[0]:
            cov = [list(row) for row in cov]  # never changed in place, so that it can be gone back to
            for i, d in enumerate(self.drift):
                cov[i][i] += elapsed * d
        gain = [_dot(row, x) for row in cov]
        total = 1.0 + _dot(gain, x)
        most = limit * math.sqrt(total)
        step = max(-most, min(y - _dot(self.mean, x), most)) / total
        self.mean = [m + g * step for m, g in zip(self.mean, gain)]
        self.cov = [[c - share * g for c, g in zip(row, gain)] for row, share in zip(cov, [g / total for g in gain])]


class _Action:
    def __init__(self, p: int, config: DriftConfig, kind: type[_Filter] = _Filter) -> None:
        self.filters = [kind(p, rate, config) for rate in config.rates]
        self.recent = [0.0] * len(config.rates)  # the action's own scores
        self.outcomes = 0
        self.chosen, self.chosen_at = 0, -1      # the serving rate, and after how many scores it was chosen
        # Recent outcomes, each with the filters as they stood before it.
        self.history: deque = deque(maxlen=config.late_limit)

    def learn(self, x: tuple[float, ...], y: float, time: int, limit: float = math.inf) -> None:
        self.history.append((x, y, time, [(f.mean, f.cov, f.time) for f in self.filters]))
        for f in self.filters:
            f.update(x, y, time, limit)

    def learn_late(self, x: tuple[float, ...], y: float, time: int, limit: float = math.inf) -> bool:
        """Goes back to before the first newer outcome and learns again
        from there, in order. False if that is too long ago."""
        newer = []
        while self.history and self.history[-1][2] > time:
            newer.append(self.history.pop())
        reachable = bool(self.history) or self.outcomes == len(newer)
        if reachable:
            for f, before in zip(self.filters, newer[-1][3]):
                f.mean, f.cov, f.time = before
            self.learn(x, y, time, limit)
            for x, y, time, _ in reversed(newer):
                self.learn(x, y, time, limit)
        else:
            self.history.extend(reversed(newer))
        return reachable


class DriftingModelManager:
    """A `ModelManager`. It replaces nothing and so never reports a
    revision; `revised` is always true because, to an investigator, any
    answer may be out of date."""

    revised = True

    def __init__(self, form: FunctionalForm | ContextForm = FunctionalForm.LINEAR, config: DriftConfig = DriftConfig()) -> None:
        if not config.rates or min(config.rates) < 0:
            raise ValueError("need at least one rate, none negative")
        if config.outlier_limit is not None and config.outlier_limit <= 0:
            raise ValueError("outlier_limit must be positive")
        self.form, self.config = form, config
        self._many = isinstance(form, ContextForm)
        self._enough = 0 if self._many else form.n_parameters  # outcomes before an action's model is trusted
        self.time = 0
        self._actions: dict[Hashable, _Action] = {}
        self._shared = [0.0] * len(config.rates)
        self._squares, self._weight = 1.0, 1.0
        self._scored = 0  # outcomes scored so far

    # -- ModelManager --------------------------------------------------

    def known_actions(self) -> set[Hashable]:
        return {a for a, own in self._actions.items() if own.outcomes > self._enough}

    def reliable(self) -> bool:
        return bool(self.known_actions())

    def predict(self, state: float | tuple[float, ...], action: Hashable) -> Prediction | None:
        own = self._actions.get(action)
        if own is None:
            return None
        c, chosen = self.config, self._choose(own)
        mean, variance = own.filters[chosen].predict(self.form.features(state), self.time + 1)
        noise = self._squares / self._weight
        if c.least_doubt:
            unchecked = max(self.time + 1 - own.filters[chosen].time, 0)
            size = _dot(state, state) if self._many else state * state
            variance += unchecked * max(c.least_doubt - c.rates[chosen], 0.0) * (1.0 + size / c.state_variance)
        return Prediction(action, mean, math.sqrt(noise), math.sqrt(noise * variance), f"{action}/{own.outcomes}.{chosen}")

    def observe(self, transition: Transition) -> ModelUpdate:
        c, x, y = self.config, self.form.features(transition.state), transition.next_state
        self.time = max(self.time, transition.time)
        own = self._actions.setdefault(transition.action, _Action(self.form.n_parameters, c, _ContextFilter if self._many else _Filter))
        if own.outcomes and transition.time < own.filters[0].time:
            # Too late to say anything about which rate predicts best now.
            if not own.learn_late(x, y, transition.time, self._error_limit()):
                return ModelUpdate(RevisionAction.RETAIN.value, reason="outcome arrived too late to use")
        else:
            if own.outcomes > self._enough:
                self._score(own, x, y, transition.time)
            own.learn(x, y, transition.time, self._error_limit())
        own.outcomes += 1
        return ModelUpdate(RevisionAction.UPDATE.value)

    def answer_sources(self) -> dict[Hashable, AnswerSource]:
        """Doubt is already in the stated uncertainty, which grows with
        the time since an action was last tried."""
        return {a: AnswerSource(False, ()) for a in self._actions}

    def last_outcome(self, action: Hashable) -> tuple[int, float] | None:
        """When the action was last tried, and what came of it."""
        own = self._actions.get(action)
        if own is None or not own.history:
            return None
        _, y, time, _ = own.history[-1]
        return time, y

    # -- how fast is it changing? --------------------------------------

    def rate(self, action: Hashable) -> float:
        """The one now serving this action."""
        return self.config.rates[self._choose(self._actions[action])]

    def shared_rate(self) -> float:
        """The one that has predicted best over all actions."""
        return self.config.rates[max(range(len(self._shared)), key=self._shared.__getitem__)]

    def _error_limit(self) -> float:
        limit = self.config.outlier_limit
        return math.inf if limit is None else limit * math.sqrt(self._squares / self._weight)

    def _choose(self, own: _Action) -> int:
        if own.chosen_at != self._scored:
            w = self.config.shared_weight
            scores = [w * shared + recent for shared, recent in zip(self._shared, own.recent)]
            own.chosen, own.chosen_at = scores.index(max(scores)), self._scored
        return own.chosen

    def _score(self, own: _Action, x: tuple[float, ...], y: float, time: int) -> None:
        c, noise, serving = self.config, self._squares / self._weight, self._choose(own)
        for i, f in enumerate(own.filters):
            mean, variance = f.predict(x, time)
            surprise = (y - mean) ** 2 / (1.0 + variance)
            score = -0.5 * (math.log1p(variance) + min(surprise / noise, c.worst_surprise))
            self._shared[i] = c.long_memory * self._shared[i] + score
            own.recent[i] = c.own_memory * own.recent[i] + score * (c.own_memory > 0)
            if i == serving:
                squares = surprise
        if c.outlier_limit is not None:
            squares = min(squares, c.outlier_limit ** 2 * noise)
        self._scored += 1
        self._squares = c.long_memory * self._squares + squares
        self._weight = c.long_memory * self._weight + 1.0


class ShortLivedAnswers(SelfModel):
    """For use with `SelfModelInvestigator`: an answer found now is
    assumed to help with the next `useful_for` choices. The doubt itself
    comes from the model manager."""

    def __init__(self, useful_for: float) -> None:
        super().__init__(1.0)
        if useful_for <= 0:
            raise ValueError("useful_for must be positive")
        self.useful_for = useful_for

    def assess(self, models: SelfReporting) -> dict[Hashable, SelfAssessment]:
        return {a: SelfAssessment(False, 0, 0.0, 0.0) for a in models.answer_sources()}

    def horizon(self, time: int, total_steps: int) -> float:
        return min(self.useful_for, super().horizon(time, total_steps))
