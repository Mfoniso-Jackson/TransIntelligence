"""Decides whether finding out more is worth what it costs
(docs/phase8-meta-intelligence.md).

`choose_investigation` is the general cost-benefit rule: take the option
with the best positive net value, or none. The investigators below apply
it to one kind of option, probing an action to see what it now does, and
differ only in how they decide. They follow the standard value-of-
information treatment (Howard, *Information Value Theory*, IEEE Trans.
Systems Science and Cybernetics 2(1), 1966): information is worth only
what it is expected to improve in later decisions.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from statistics import NormalDist
from typing import Callable, Hashable, Iterable, Sequence

from transintelligence.agents.interfaces import ModelManager, Probe
from transintelligence.prediction import Prediction, Transition


class InvestigationKind(str, Enum):
    GATHER_OBSERVATION = "gather_observation"
    TEST_HYPOTHESIS = "test_hypothesis"
    RUN_SIMULATION = "run_simulation"
    COLLECT_SAMPLES = "collect_samples"
    COMPARE_MODELS = "compare_models"
    ASK_HUMAN = "ask_human"


@dataclass(frozen=True)
class InvestigationOption:
    kind: InvestigationKind
    description: str
    expected_value: float
    cost: float

    @property
    def net_value(self) -> float:
        return self.expected_value - self.cost


def choose_investigation(options: Iterable[InvestigationOption], budget: float = math.inf,
                         minimum_net_value: float = 0.0) -> InvestigationOption | None:
    """None means "stop investigating": nothing affordable is worth it."""
    affordable = [o for o in options if o.cost <= budget and o.net_value > minimum_net_value]
    return max(affordable, key=lambda o: o.net_value) if affordable else None


_ROOT3 = math.sqrt(3.0)
# Equally likely results of a probe. The value of information has a kink
# where the choice flips, which a few Gauss-Hermite nodes can step right
# over, so this grid is much denser.
_RESULTS = tuple(NormalDist().inv_cdf((i + 0.5) / 41) for i in range(41))


def expected_value_of_probing(means: dict[Hashable, float], variances: dict[Hashable, float], action: Hashable,
                              noise_variance: float, samples: int, utility: Callable[[float], float]) -> float:
    """Expected gain in one later decision from first observing `action`
    `samples` times. `means`/`variances` describe independent Gaussian
    beliefs about where each action would lead. Never negative, and zero
    when no plausible result would change the choice."""
    def expected_utility(mean: float, variance: float) -> float:
        # Three-point Gauss-Hermite rule: exact for utilities up to fifth degree.
        d = _ROOT3 * math.sqrt(variance)
        return (utility(mean - d) + 4.0 * utility(mean) + utility(mean + d)) / 6.0

    prior_variance = variances[action]
    if prior_variance <= 0:
        return 0.0
    others = [expected_utility(means[a], variances[a]) for a in means if a != action]
    best_other = max(others) if others else -math.inf
    posterior_variance = 1.0 / (1.0 / prior_variance + samples / noise_variance)
    spread = math.sqrt(prior_variance - posterior_variance)
    # The same grid gives both sides, so rounding cannot create value.
    after = [expected_utility(means[action] + spread * x, posterior_variance) for x in _RESULTS]
    without = max(sum(after) / len(after), best_other)
    return max(sum(max(v, best_other) for v in after) / len(after) - without, 0.0)


class _Investigator:
    """Common ground: never probe before there is a model to doubt."""

    def propose(self, state: float, models: ModelManager, actions: Sequence[Hashable], time: int) -> Probe | None:
        if not models.known_actions():
            return None
        return self._propose(state, models, actions, time)

    def _propose(self, state, models, actions, time) -> Probe | None:
        raise NotImplementedError

    def observe(self, prediction: Prediction | None, transition: Transition) -> None:
        pass

    def revised(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> None:
        pass


class RandomInvestigator(_Investigator):
    def __init__(self, rate: float, rng: random.Random) -> None:
        self.rate, self.rng = rate, rng

    def _propose(self, state, models, actions, time):
        if self.rng.random() >= self.rate:
            return None
        return Probe(self.rng.choice(list(actions)), "random check")


class PeriodicInvestigator(_Investigator):
    """Every `interval` steps, cycling through the actions."""

    def __init__(self, interval: int) -> None:
        self.interval, self._next = interval, 0

    def _propose(self, state, models, actions, time):
        if time % self.interval:
            return None
        self._next += 1
        return Probe(actions[self._next % len(actions)], "scheduled check")


class _ChangeBelief(_Investigator):
    """Tracks, per action, the probability that its effect has changed
    since the model learned it. It grows by `hazard` per unobserved step
    and is updated by Bayes' rule on each outcome: no change predicts
    error variance sigma^2, a change predicts sigma^2 + shift_sigma^2.
    Evidence *of* change spreads to all actions, since regimes usually
    move together; evidence of stability stays with the action seen.

    Once a new model serves, the doubt is dropped for the actions it has
    learned itself. Actions it still answers for with an ancestor's
    prediction stay doubtful until it learns them too."""

    def __init__(self, hazard: float, shift_sigma: float) -> None:
        if not 0.0 <= hazard < 1.0 or shift_sigma <= 0:
            raise ValueError("need 0 <= hazard < 1 and shift_sigma > 0")
        self.hazard, self.shift_sigma = hazard, shift_sigma
        self._changed: dict[Hashable, tuple[float, int]] = {}  # probability, as of time
        self._unseen = (0.0, 0)  # the same, for actions with no outcome yet
        self._inherited: set[Hashable] = set()

    def change_probability(self, action: Hashable, time: int) -> float:
        p, since = self._changed.get(action, self._unseen)
        return 1.0 - (1.0 - p) * (1.0 - self.hazard) ** max(time - since, 0)

    def observe(self, prediction: Prediction | None, transition: Transition) -> None:
        if prediction is None:
            self._unseen = (0.0, transition.time)
            return
        time, action = transition.time, transition.action
        self._track(prediction, time)
        prior = self.change_probability(action, time)
        base = prediction.total_sigma ** 2
        wide = base + self.shift_sigma ** 2
        squared = (transition.next_state - prediction.mean) ** 2
        log_ratio = 0.5 * math.log(base / wide) + 0.5 * squared * (1 / base - 1 / wide)
        odds = prior / max(1.0 - prior, 1e-12) * math.exp(min(log_ratio, 50.0))
        posterior = min(odds / (1.0 + odds), 1.0 - 1e-9)
        self._changed[action] = (posterior, time)
        # An inherited prediction failing says nothing new about the serving model.
        if posterior > 0.5 and not prediction.inherited:
            for other in list(self._changed):
                if self.change_probability(other, time) < posterior:
                    self._changed[other] = (posterior, time)
            self._unseen = (posterior, time)

    def revised(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> None:
        for action in actions:
            prediction = models.predict(0.0, action)
            if prediction is not None and prediction.inherited:
                self._inherited.add(action)
            elif prediction is not None:
                self._changed[action] = (0.0, time)
                self._inherited.discard(action)

    def _track(self, prediction: Prediction, time: int) -> None:
        """Drops the doubt about an action once the serving model has
        learned it, having inherited it until now."""
        if prediction.action in self._inherited and not prediction.inherited:
            self._inherited.discard(prediction.action)
            self._changed[prediction.action] = (0.0, time)

    def variance(self, prediction: Prediction, time: int) -> float:
        """Uncertainty about where the action leads, outcome noise excluded."""
        self._track(prediction, time)
        return prediction.epistemic_sigma ** 2 + self.change_probability(prediction.action, time) * self.shift_sigma ** 2


class UncertaintyInvestigator(_ChangeBelief):
    """Probes the least certain action once its uncertainty passes a
    threshold, whether or not that matters for any decision."""

    def __init__(self, threshold: float, hazard: float, shift_sigma: float) -> None:
        super().__init__(hazard, shift_sigma)
        self.threshold = threshold

    def _propose(self, state, models, actions, time):
        sigmas = {a: math.sqrt(self.variance(p, time)) for a in actions for p in (models.predict(state, a),) if p}
        worst = max(sigmas, key=sigmas.get)
        if sigmas[worst] <= self.threshold:
            return None
        return Probe(worst, f"uncertainty {sigmas[worst]:.3f} exceeds {self.threshold}")


class ValueOfInformationInvestigator(_ChangeBelief):
    """Probes only if the expected improvement in future decisions
    outweighs the cost. The improvement is averaged over recently seen
    states and counted for the decisions left before the information is
    expected to go stale (about 1 / hazard) or the task ends.

    Myopic: it values one batch of `batch` probes at a time, assumes the
    model will absorb what they show, and treats actions as independent."""

    def __init__(self, cost: float, utility: Callable[[float], float], hazard: float, shift_sigma: float,
                 total_steps: int, batch: int = 5, review_interval: int = 1, n_states: int = 8) -> None:
        super().__init__(hazard, shift_sigma)
        self.cost, self.utility, self.total_steps = cost, utility, total_steps
        self.batch, self.review_interval = batch, review_interval
        self._states: deque[float] = deque(maxlen=n_states)

    def options(self, models: ModelManager, actions: Sequence[Hashable], time: int) -> dict[Hashable, InvestigationOption]:
        remaining = max(self.total_steps - time, 0)
        useful = min(remaining, 1.0 / self.hazard) if self.hazard > 0 else remaining
        gain = dict.fromkeys(actions, 0.0)
        for s in self._states:
            predictions = {a: p for a in actions for p in (models.predict(s, a),) if p is not None}
            means = {a: p.mean for a, p in predictions.items()}
            variances = {a: self.variance(p, time) for a, p in predictions.items()}
            for a, p in predictions.items():
                gain[a] += expected_value_of_probing(means, variances, a, p.aleatoric_sigma ** 2, self.batch, self.utility)
        return {a: InvestigationOption(InvestigationKind.COLLECT_SAMPLES, f"probe {a!r}",
                                       g / len(self._states) * useful, self.cost * self.batch) for a, g in gain.items()}

    def _propose(self, state, models, actions, time):
        self._states.append(state)
        if time % self.review_interval:
            return None
        options = self.options(models, actions, time)
        best = choose_investigation(options.values())
        if best is None:
            return None
        action = next(a for a, o in options.items() if o is best)
        return Probe(action, f"worth {best.expected_value:.2f} for a cost of {best.cost:.2f}")
