"""A narrow self-model: what the agent knows about its own answers after
revising its model (docs/phase9-self-model.md).

After a change the governor answers for some actions from data gathered
since, and for others from what it knew before. The second kind may be
out of date, and a greedy agent never finds out, because it does not try
an action it believes to be poor. The self-model represents this: for
each action, where the answer comes from, how often it has been checked
since the change, and hence how likely it is to be wrong. It retries an
action when finding out is worth more than the retry gives up.

This is bookkeeping about predictions. Nothing here is, or is claimed to
be, self-awareness.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Protocol, Sequence

from transintelligence.agents.interfaces import Probe
from transintelligence.prediction import Prediction, Transition
from .controller import AnswerSource
from .investigation import _Investigator, expected_value_of_probing


class SelfReporting(Protocol):
    """A model manager that can say where its answers come from."""

    revised: bool

    def predict(self, state: float, action: Hashable) -> Prediction | None: ...
    def answer_sources(self) -> dict[Hashable, AnswerSource]: ...


@dataclass(frozen=True)
class SelfAssessment:
    """What the agent believes about one of its own answers."""

    from_before: bool
    checks: int           # outcomes since the change
    doubt: float          # probability that the answer is out of date
    likely_error: float   # expected squared error of the answer if it is
    unlearned: int = 0    # recent outcomes its stated uncertainty does not yet reflect


class SelfModel:
    """`shift` is the assumed size of a change in an action's effect."""

    def __init__(self, shift: float) -> None:
        if shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = shift
        # Running sums per action, valid for one model: (model id, checks, last one, errors, variances)
        self._sums: dict[Hashable, tuple[str, int, Transition, float, float]] = {}

    def assess(self, models: SelfReporting) -> dict[Hashable, SelfAssessment]:
        """Answers learned since the change are not doubted. For the others
        the prior is the share of actions found changed so far, and each
        outcome since the change confirms or undermines the answer."""
        sources = models.answer_sources()
        if not models.revised:
            return {a: SelfAssessment(False, 0, 0.0, 0.0, s.unlearned) for a, s in sources.items()}
        relearned = sum(not s.from_before for s in sources.values())
        held = sum(s.from_before and len(s.since) > 1 for s in sources.values())
        return {a: SelfAssessment(s.from_before, len(s.since),
                                  *(self._doubt(models, a, s, self.prior(a, relearned, held)) if s.from_before else (0.0, 0.0)), s.unlearned)
                for a, s in sources.items()}

    def prior(self, action: Hashable, relearned: int, held: int) -> float:
        """Probability that an unchecked answer about `action` is out of
        date, given how many answers have failed and held since the change."""
        return (1 + relearned) / (2 + relearned + held)

    def horizon(self, time: int, total_steps: int) -> float:
        """For how many more steps an answer found now would be of use."""
        return max(total_steps - time, 0)

    def _doubt(self, models: SelfReporting, action: Hashable, source: AnswerSource, prior: float) -> tuple[float, float]:
        """Bayes' rule: an outdated answer misses by one common offset,
        about which each check also says something."""
        n, prior_variance = len(source.since), self.shift ** 2
        if not n:
            return prior, prior_variance
        errors, variance = self._add_up(models, action, source.since)
        variance /= n
        wide = variance + n * prior_variance
        offset, offset_variance = errors * prior_variance / wide, prior_variance * variance / wide
        log_odds = (math.log(prior / (1 - prior)) + 0.5 * math.log(variance / wide)
                    + 0.5 * errors ** 2 * prior_variance / (variance * wide))
        return 1.0 / (1.0 + math.exp(-min(log_odds, 50.0))), offset ** 2 + offset_variance


    def _add_up(self, models: SelfReporting, action: Hashable, since: tuple[Transition, ...]) -> tuple[float, float]:
        """Sums of the answers' errors and stated variances over the
        checks, without revisiting those already counted."""
        model = models.predict(0.0, action).model_id
        known = self._sums.get(action)
        if model and known and known[0] == model and known[1] <= len(since) and since[known[1] - 1] is known[2]:
            _, done, _, errors, variance = known
        else:
            done, errors, variance = 0, 0.0, 0.0
        for t in since[done:]:
            p = models.predict(t.state, action)
            errors += t.next_state - p.mean
            variance += p.total_sigma ** 2
        self._sums[action] = (model, len(since), since[-1], errors, variance)
        return errors, variance


class RecheckInvestigator(_Investigator):
    """After a revision, tries every action `checks` times: a fixed
    schedule that needs no self-model."""

    def __init__(self, checks: int) -> None:
        self.checks = checks

    def _propose(self, state, models, actions, time):
        if not models.revised:
            return None
        sources = models.answer_sources()
        counts = {a: len(sources[a].since) if a in sources else 0 for a in actions}
        least = min(actions, key=counts.get)
        return Probe(least, f"{counts[least]} checks since the change") if counts[least] < self.checks else None


class SelfModelInvestigator(_Investigator):
    """Retries an action when the expected improvement in the decisions
    still to come exceeds what trying it gives up now. Myopic: it values
    `batch` retries at a time."""

    def __init__(self, self_model: SelfModel, utility: Callable[[float], float], total_steps: int,
                 batch: int = 3, n_states: int = 8) -> None:
        self.self_model, self.utility, self.total_steps, self.batch = self_model, utility, total_steps, batch
        self._states: deque[float] = deque(maxlen=n_states)

    def assess(self, models: SelfReporting) -> dict[Hashable, SelfAssessment]:
        return self.self_model.assess(models)

    def _propose(self, state, models, actions, time):
        self._states.append(state)
        if not models.revised:
            return None
        own = self.assess(models)
        now = {a: self.utility(p.mean) for a in actions for p in (models.predict(state, a),) if p is not None}
        best, forecasts, usual_cost = max(now.values()), {}, dict.fromkeys(now, 0.0)
        for s in self._states:  # often repeated, or all the same where there is no state
            if s not in forecasts:
                forecasts[s] = {a: models.predict(s, a) for a in now}
            predictions = forecasts[s]
            worths = {a: self.utility(p.mean) for a, p in predictions.items()}
            top = max(worths.values())
            for a, worth in worths.items():
                usual_cost[a] += top - worth
        n, remaining = len(self._states), self.self_model.horizon(time, self.total_steps)
        # Not what a greedy agent would do anyway, and no dearer here than usual.
        gain = {a: 0.0 for a in now if 0 < best - now[a] <= usual_cost[a] / n}
        gains: dict[Any, dict[Hashable, float]] = {}
        for s in self._states if gain else ():
            if s not in gains:
                predictions = forecasts[s]
                means = {a: p.mean for a, p in predictions.items()}
                variances = {a: self._variance(p, own[a]) for a, p in predictions.items()}
                gains[s] = {a: expected_value_of_probing(means, variances, a, predictions[a].aleatoric_sigma ** 2,
                                                         self.batch, self.utility) for a in gain}
            for a in gain:
                gain[a] += gains[s][a]
        net = {a: g * remaining / n - (best - now[a]) * self.batch for a, g in gain.items()}
        if not net:
            return None
        action = max(net, key=net.get)
        if net[action] <= 0:
            return None
        return Probe(action, f"doubt {own[action].doubt:.2f}; worth {net[action]:.2f} more than it gives up")

    def _variance(self, prediction: Prediction, own: SelfAssessment) -> float:
        noise = prediction.aleatoric_sigma ** 2
        stated = prediction.epistemic_sigma ** 2
        return stated * noise / (noise + own.unlearned * stated) + own.doubt * own.likely_error
