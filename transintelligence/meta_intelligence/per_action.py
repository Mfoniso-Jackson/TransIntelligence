"""`PerActionGovernor`: detects and revises each action's model on its own
(docs/adaptive-model-governance.md).

`AdaptiveModelGovernor` runs one challenge at a time for one model of all
actions. When changes are frequent it is often still settling the last
one (experiment 29). Here every action has its own model, its own
evidence and its own revisions, so changes are handled in parallel.

After each outcome three explanations of the action's latest outcomes
compete:

- nothing changed, though any single outcome may be an outlier;
- the action's effect has moved by a constant;
- its behaviour has changed in some other way, and needs a new fit.

A model is revised when one of the last two is more likely than the first
by a set factor. Allowing for outliers is what keeps a burst of noise from
looking like change: outliers do not agree with one another.

After a constant move, the old data shifted by that amount are kept for as
long as new outcomes do not contradict them, so the first corrected answer
is available at once. That is an assumption about how worlds tend to
change. Where it is wrong, the third explanation and the check at each
refit have to catch it, which takes more outcomes.
"""
from __future__ import annotations

import math
from bisect import insort
from dataclasses import dataclass, field, replace
from typing import Hashable, Sequence

from transintelligence.agents.interfaces import ModelUpdate
from transintelligence.prediction import Prediction, Transition
from transintelligence.world_models import FunctionalForm, ProbabilisticDynamicsModel
from .controller import AnswerSource
from .interfaces import RevisionAction
from .local_revision import squared_error, still_valid


@dataclass(frozen=True)
class PerActionConfig:
    evidence: float = 10.0        # log likelihood ratio needed to revise
    shift: float = 2.0            # typical size of a move in an action's effect
    outlier_rate: float = 0.05
    outlier_scale: float = 10.0   # outliers are this many times noisier
    window: int = 40              # latest outcomes per action searched for a change
    keep_shifted: bool = True     # False: after any change, learn from new outcomes only
    learn_moves: bool = False     # judge from its own record how far to trust shifted data
    judged_after: int = 20        # outcomes after which a change is entered in the record
    tilt: float = 0.5             # typical size of a change in shape
    valid_alpha: float = 0.01     # level at which shifted old data are dropped
    max_samples: int = 1000       # per action


@dataclass
class _Outcome:
    transition: Transition
    error: float        # against the model that served when it arrived
    outlier: bool = False


@dataclass(frozen=True)
class Revision:
    """One entry of the audit trail."""

    time: int
    action: Hashable
    onset: int
    kind: str           # "moved" | "refitted"
    move: float
    log_evidence: float
    replaced: ProbabilisticDynamicsModel


@dataclass
class _ActionModel:
    model: ProbabilisticDynamicsModel | None = None
    kept: list[Transition] = field(default_factory=list)       # older data, shifted to the present
    fresh: list[_Outcome] = field(default_factory=list)        # since the last change, by time
    start: int = 0
    version: int = 0           # revisions
    fits: int = 0
    uses_kept: bool = False
    checked: bool = True       # whether the last change has been entered in the record,
    counted: float | None = None  # and if so, as how much of a move
    outdated: bool = False     # known to be wrong, but nothing better can be fitted yet

    def model_id(self, action: Hashable) -> str:
        """New at every fit, so that a prediction can be traced to the
        coefficients behind it."""
        return f"{action}/{self.version}.{self.fits}"


class PerActionGovernor:
    """A `ModelManager`. It also reports where its answers come from, so
    the investigators in `self_model` work with it."""

    def __init__(self, form: FunctionalForm = FunctionalForm.LINEAR, config: PerActionConfig = PerActionConfig()) -> None:
        self.form, self.config = form, config
        self.revisions: list[Revision] = []
        self.rows_fitted = 0
        self._actions: dict[Hashable, _ActionModel] = {}
        self.moves, self.others = 1.0, 1.0  # changes found to be constant moves, and not; from an even prior
        self._last_change = 0  # onset of the latest change found in any action

    # -- ModelManager --------------------------------------------------

    @property
    def revised(self) -> bool:
        return bool(self.revisions)

    def known_actions(self) -> set[Hashable]:
        return {a for a, m in self._actions.items() if m.model is not None}

    def reliable(self) -> bool:
        return bool(self.known_actions())

    def predict(self, state: float, action: Hashable) -> Prediction | None:
        own = self._actions.get(action)
        if own is None or own.model is None:
            return None
        return own.model.predict_distribution(state, action, own.model_id(action))

    def observe(self, transition: Transition) -> ModelUpdate:
        own = self._actions.setdefault(transition.action, _ActionModel())
        if transition.time < own.start:
            return ModelUpdate(RevisionAction.RETAIN.value, reason="outcome predates the last change")
        prediction = self.predict(transition.state, transition.action)
        error = transition.next_state - prediction.mean if prediction is not None else 0.0
        sigma = self._noise()
        outcome = _Outcome(transition, error, prediction is not None and not own.outdated and abs(error) > 4 * math.hypot(sigma, prediction.epistemic_sigma))
        insort(own.fresh, outcome, key=lambda o: o.transition.time)
        if len(own.fresh) > self.config.max_samples:
            del own.fresh[0]
        if prediction is not None and not own.outdated:
            found = self._find_change(own, sigma)
            if found is not None:
                return self._revise(transition, own, *found)
        n = len(own.fresh)
        if own.model is None or n < 60 or n % 10 == 0:
            self._refit(transition.action, own)
        return ModelUpdate(RevisionAction.UPDATE.value, own.model_id(transition.action))

    def answer_sources(self) -> dict[Hashable, AnswerSource]:
        """An action not found changed since the latest change elsewhere
        still answers from before it."""
        sources = {}
        for action, own in self._actions.items():
            if own.model is None:
                continue  # tried, but no answer yet
            since = tuple(o.transition for o in own.fresh if o.transition.time >= self._last_change) if self.revised else ()
            sources[action] = AnswerSource(self.revised and own.start < self._last_change, since)
        return sources

    # -- detecting -----------------------------------------------------

    def _noise(self) -> float:
        """Pooled over actions, which share it by assumption."""
        total = dof = 0.0
        for own in self._actions.values():
            if own.model is not None:
                d = own.model.n_samples - self.form.n_parameters
                total, dof = total + d * own.model.noise_sigma ** 2, dof + d
        return math.sqrt(total / dof) if dof else 1.0

    def _find_change(self, own: _ActionModel, sigma: float) -> tuple[int, str, float, float] | None:
        """(how many of the latest outcomes follow the change, kind, move,
        log evidence), or None."""
        c = self.config
        v, q, p = sigma ** 2, c.shift ** 2, self.form.n_parameters
        recent = own.fresh[-c.window:]
        trust = self.move_probability() if c.learn_moves else 0.5
        for_move, for_other = math.log(2 * trust), math.log(2 * (1 - trust))
        clean, wide = math.log(1 - c.outlier_rate), math.log(c.outlier_rate / c.outlier_scale)
        best, unchanged, total, squares = None, 0.0, 0.0, 0.0
        for m, o in enumerate(reversed(recent), start=1):
            e2 = o.error ** 2
            a, b = clean - e2 / (2 * v), wide - e2 / (2 * v * c.outlier_scale ** 2)
            unchanged += max(a, b) + math.log1p(math.exp(-abs(a - b)))
            total, squares = total + o.error, squares + e2
            moved = 0.5 * math.log(v / (v + m * q)) - squares / (2 * v) + total ** 2 * q / (2 * v * (v + m * q)) + for_move
            if best is None or moved - unchanged > best[3]:
                best = (m, "moved", total * q / (v + m * q), moved - unchanged)
            if m >= 2 * p + 2 and m % 4 == 0 and unchanged < -4 * p:
                sse = squared_error([x.transition for x in recent[-m:]], self.form)
                if sse is not None:
                    refitted = -sse / (2 * v) - 0.5 * p * math.log(m * q / v) + for_other
                    if refitted - unchanged > best[3]:
                        best = (m, "refitted", 0.0, refitted - unchanged)
        return best if best is not None and best[3] > c.evidence else None

    # -- learning how this world changes -------------------------------

    def move_probability(self) -> float:
        """That the next change will be a constant move, from the record."""
        return self.moves / (self.moves + self.others)

    def _prior_for(self, own: _ActionModel) -> float:
        """The record without the action's last change, whose own evidence
        is weighed separately."""
        if own.counted is None:
            return self.move_probability()
        return (self.moves - own.counted) / (self.moves + self.others - 1.0)

    def _evidence_of_move(self, before: Sequence[Transition], after: Sequence[Transition]) -> float:
        """Log likelihood ratio: the action behaves as before up to a
        constant, against it having changed shape."""
        p, n = self.form.n_parameters, len(after)
        old = ProbabilisticDynamicsModel.fit(before, self.form)
        if old is None or n <= p:
            return 0.0
        errors = [replace(t, next_state=t.next_state - old.predict(t.state, t.action)) for t in after]
        free = squared_error(errors, self.form)
        if free is None:
            return 0.0
        mean = sum(t.next_state for t in errors) / n
        same = sum((t.next_state - mean) ** 2 for t in errors)
        v = max(self._noise() ** 2, free / (n - p) if n - p >= 5 else 0.0)
        # Marginal over changes in shape of size `tilt`. With few or noisy
        # outcomes it goes to zero: they say nothing either way.
        informative = n * self.config.tilt ** 2 / v
        return 0.5 * (p - 1) * math.log1p(informative) - (same - free) / (2 * v) * informative / (1 + informative)

    def _enter_in_record(self, own: _ActionModel, since: Sequence[_Outcome]) -> None:
        """Counts the last change once, by how likely it was a move. A
        change too little is known about is left out."""
        after = [o.transition for o in since if not o.outlier]
        if own.checked or not own.kept or len(after) < 2 * self.form.n_parameters:
            return
        own.checked = True
        trust = self.move_probability()
        log_odds = math.log(trust / (1 - trust)) + self._evidence_of_move(own.kept, after)
        was_move = 1.0 / (1.0 + math.exp(-max(min(log_odds, 50.0), -50.0)))
        self.moves, self.others = self.moves + was_move, self.others + 1.0 - was_move
        own.counted = was_move

    # -- revising ------------------------------------------------------

    def _revise(self, latest: Transition, own: _ActionModel, count: int, kind: str, move: float, evidence: float) -> ModelUpdate:
        if self.config.learn_moves:
            self._enter_in_record(own, own.fresh[:-count])
            if kind == "refitted":
                move = sum(o.error for o in own.fresh[-count:]) / count
        since = own.fresh[-count:]
        onset = since[0].transition.time
        self.revisions.append(Revision(latest.time, latest.action, onset, kind, move, evidence, own.model))
        before = own.kept * own.uses_kept + [o.transition for o in own.fresh[:-count] if not o.outlier]
        own.kept = [replace(t, next_state=t.next_state + move) for t in before[-self.config.max_samples:]] \
            if self.config.learn_moves or kind == "moved" and self.config.keep_shifted else []
        own.checked, own.counted = False, None
        own.fresh = [_Outcome(o.transition, o.error - move) for o in since]
        own.start, own.version, own.outdated = onset, own.version + 1, True
        self._last_change = max(self._last_change, onset)
        self._refit(latest.action, own)
        return ModelUpdate(RevisionAction.SWITCH.value, own.model_id(latest.action),
                           f"{latest.action!r} {kind} at {onset}", changed=True)

    def _refit(self, action: Hashable, own: _ActionModel) -> None:
        fresh = [o.transition for o in own.fresh if not o.outlier]
        if self.config.learn_moves:
            if len(fresh) >= self.config.judged_after:
                self._enter_in_record(own, own.fresh)
            trust = self._prior_for(own)
            own.uses_kept = bool(own.kept) and math.log(trust / (1 - trust)) + self._evidence_of_move(own.kept, fresh) >= 0
        else:
            own.uses_kept = bool(own.kept) and (not fresh or action in still_valid(
                {action: own.kept}, {action: fresh}, self.form, self._noise(), self.config.valid_alpha))
        data = own.kept + fresh if own.uses_kept else fresh
        self.rows_fitted += len(data)
        model = ProbabilisticDynamicsModel.fit(data, self.form)
        if model is not None:
            if own.outdated:  # errors so far were against the old model
                for o in own.fresh:
                    o.error = o.transition.next_state - model.predict(o.transition.state, action)
            own.model, own.outdated = model, False
            own.fits += 1
