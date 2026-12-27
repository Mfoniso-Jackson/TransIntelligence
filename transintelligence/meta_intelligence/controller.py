"""`AdaptiveModelGovernor`: decides when an agent's model should be kept,
updated, challenged, replaced, rolled back or suspended
(docs/adaptive-model-governance.md).

It implements the same `ModelManager` protocol as Phase 7's plain
learner, so `AdaptiveAgent` needs no change to use it.

A diagnosis never replaces a model. It only opens a *challenge*: the
incumbent keeps serving while challengers -- a model trained on data
since the estimated onset, and previously retired models -- predict the
same outcomes. A challenger is promoted once the likelihood ratio in its
favour reaches `K / alpha` (K challengers). When the incumbent is right
and the shared sigma is not too small, that ratio is a non-negative
supermartingale for a challenger scored only on data it had not seen, so
by Ville's inequality (1939) the chance of ever promoting it wrongly is
at most alpha / K however often one looks. This is Wald's (1945)
sequential test applied to prequential predictions (Dawid, 1984). Two
things weaken the guarantee in practice: the incumbent's parameters are
estimates, and a recalled model is scored from an onset picked using the
same data.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Hashable, Sequence

from transintelligence.agents.interfaces import ModelUpdate
from transintelligence.prediction import Prediction, Transition
from transintelligence.world_models import FunctionalForm, ProbabilisticDynamicsModel
from .diagnostics import Diagnosis, ErrorPattern, ModelDiagnostics, consistent_error_p_value
from .interfaces import GovernanceDecision, ModelSpec, RevisionAction
from .local_revision import by_action, still_valid
from .model_registry import DataReference, ModelRecord, ModelRegistry, ModelStatus
from .monitor import AssumptionCheck, AssumptionMonitor
from .revision_value import RevisionValue
from .uncertainty import ResidualRecord, UncertaintyReport, assess_uncertainty


@dataclass(frozen=True)
class GovernorConfig:
    review_interval: int = 10
    refit_interval: int = 20
    min_initial_samples: int = 40
    max_training_samples: int = 4000  # small caps discard early varied data, leaving only what a greedy policy visits
    max_residuals: int = 300
    alpha: float = 0.01              # chance of promoting a wrong challenger (see module docstring)
    min_challenge_evaluations: int = 8
    max_challenge_evaluations: int = 150
    cooldown: int = 50               # outcomes to wait after a failed challenge
    max_recalled: int = 4            # retired models re-tested per challenge
    recall_retired: bool = True
    require_evidence: bool = True    # False: promote on any lead after the minimum evaluations
    suspend_mean_z2: float | None = 25.0  # None: never suspend
    suspend_alpha: float | None = 0.05   # also require errors that lean one way per action; None: size alone suffices
    local_alpha: float | None = 0.01  # keep pre-change data of actions not shown to differ at this level; None: discard all


@dataclass
class _Challenger:
    record: ModelRecord
    spec: ModelSpec
    recalled: bool
    data: list[Transition] = field(default_factory=list, repr=False)  # what a fresh challenger was fitted to
    log_evidence: float = 0.0
    evaluations: int = 0
    own_squared_error: float = 0.0
    incumbent_squared_error: float = 0.0


Older = dict[Hashable, list[Transition]]  # pre-change data by action


@dataclass
class _Challenge:
    onset: int
    diagnosis: Diagnosis
    older: Older = field(default_factory=dict)
    challengers: list[_Challenger] = field(default_factory=list)
    outcomes: int = 0


@dataclass(frozen=True)
class AnswerSource:
    from_before: bool                  # rests, at least partly, on data from before the last change
    since: tuple[Transition, ...]      # outcomes of this action since that change
    unlearned: int = 0                 # how many outcomes the model has not been refitted on yet


class AdaptiveModelGovernor:
    def __init__(self, specs: Sequence[ModelSpec] = (ModelSpec.of(FunctionalForm.LINEAR),),
                 config: GovernorConfig = GovernorConfig(), diagnostics: ModelDiagnostics | None = None,
                 registry: ModelRegistry | None = None, value: RevisionValue | None = None) -> None:
        """`specs[0]` is the initial model family; the others are tried
        as challengers whenever a challenge opens. With `value`, a
        challenger must also be worth the price of replacing the model."""
        if not specs:
            raise ValueError("at least one model specification is required")
        self.specs = tuple(specs)
        self.config = config
        self.diagnostics = diagnostics or ModelDiagnostics()
        self.registry = registry or ModelRegistry()
        self.value = value
        self.decisions: list[GovernanceDecision] = []
        self.suspended = False
        self.revised = False  # whether the serving model was ever replaced
        self.rows_fitted = 0
        self._log: list[Transition] = []          # every outcome, in order of decision time
        self._times: list[int] = []
        self._spec_of: dict[str, ModelSpec] = {}
        self._intervals: list[tuple[int, int | None]] = [(0, None)]  # log times the serving model may train on
        self._older: Older = {}  # data from before those intervals, used for actions found unchanged
        # Each served model's own-regime log times and older data. Its training
        # reference would not do: that also covers older data it pooled.
        self._regime_of: dict[str, tuple[tuple[tuple[int, int], ...], Older]] = {}
        self._on_older: set[Hashable] = set()  # actions still answered using data from before the last change
        self._residuals: list[ResidualRecord] = []  # serving model's, since it began to serve
        self._predictions: list[Prediction] = []
        self._challenge: _Challenge | None = None
        self._since_review = self._since_refit = 0
        self._cooldown = 0
        self._covered_by: tuple[str | None, dict[Hashable, ModelRecord]] = (None, {})

    # -- ModelManager --------------------------------------------------

    def known_actions(self) -> set[Hashable]:
        return set(self._coverage())

    def predict(self, state: float, action: Hashable) -> Prediction | None:
        record = self._coverage().get(action)
        if record is None:
            return None
        p = record.model.predict_distribution(state, action, record.id)
        return p if record.id == self._serving_id else replace(p, inherited=True)

    def reliable(self) -> bool:
        return self.registry.serving is not None and not self.suspended

    def observe(self, transition: Transition) -> ModelUpdate:
        # Everything is scored on this outcome before anything learns from it.
        # An outcome that arrives after a later change was acted on says
        # nothing about the model serving now, so it is only logged.
        overtaken = self.revised and transition.time < self._intervals[-1][0]
        prediction = self.predict(transition.state, transition.action)
        if prediction is not None and not overtaken:
            self._residuals.append(ResidualRecord.score(prediction, transition))
            self._predictions.append(prediction)
            if len(self._residuals) > self.config.max_residuals:
                keep = self.config.max_residuals // 2
                self._residuals, self._predictions = self._residuals[-keep:], self._predictions[-keep:]
            self._score_challengers(transition, prediction)
        # Late feedback is filed under when the decision was taken.
        position = bisect_left(self._times, transition.time + 1)
        self._times.insert(position, transition.time)
        self._log.insert(position, transition)

        self._cooldown = max(0, self._cooldown - 1)
        self._since_review += 1
        self._since_refit += 1
        if self._since_review < self.config.review_interval:
            return ModelUpdate(RevisionAction.RETAIN.value, self._serving_id)
        self._since_review = 0
        decision = self._review(transition.time)
        self.decisions.append(decision)
        return ModelUpdate(decision.action.value, decision.model_id, decision.reason,
                           changed=decision.action in (RevisionAction.SWITCH, RevisionAction.ROLLBACK))

    # -- inspection ----------------------------------------------------

    def uncertainty(self, window: int = 60) -> UncertaintyReport:
        return assess_uncertainty(self._residuals[-window:], self._predictions[-window:])

    def check_assumptions(self, monitor: AssumptionMonitor = AssumptionMonitor()) -> tuple[AssumptionCheck, ...]:
        serving = self.registry.serving
        return monitor.check(serving.assumptions, self._residuals) if serving is not None else ()

    def answer_sources(self) -> dict[Hashable, AnswerSource]:
        """Where each action's prediction comes from. After a replacement,
        some answers still rest on what was learned before the change."""
        start = self._intervals[-1][0]
        fresh = by_action(self._log[bisect_left(self._times, start):]) if self.revised else {}
        unlearned = Counter(t.action for t in self._log[len(self._log) - self._since_refit:])
        return {a: AnswerSource(a in self._on_older, tuple(fresh.get(a, ())), unlearned[a]) for a in self._coverage()}

    # -- review --------------------------------------------------------

    def _review(self, now: int) -> GovernanceDecision:
        if self.registry.serving is None:
            return self._train_initial(now)
        if self._challenge is not None:
            return self._continue_challenge(now)

        diagnosis = self.diagnostics.diagnose(self._residuals)
        report = self.uncertainty()
        self.registry.evaluate(self._serving_id, now, {"rmse": report.empirical_rmse or 0.0},
                               diagnosis.pattern.value, report.calibration.status)
        if diagnosis.pattern is ErrorPattern.INSUFFICIENT_DATA:
            # Too little to judge the model, but not to improve it.
            return self._refit(now, diagnosis) or GovernanceDecision(
                now, RevisionAction.REQUEST_EVIDENCE, self._serving_id, diagnosis, reason=diagnosis.explanation)
        if diagnosis.calls_for_revision and self._cooldown == 0:
            return self._open_challenge(now, diagnosis)
        if self._since_refit >= self.config.refit_interval and not diagnosis.calls_for_revision:
            refit = self._refit(now, diagnosis)
            if refit is not None:
                return refit
        return GovernanceDecision(now, RevisionAction.RETAIN, self._serving_id, diagnosis,
                                  reason=diagnosis.explanation)

    def _train_initial(self, now: int) -> GovernanceDecision:
        if len(self._log) >= self.config.min_initial_samples:
            record = self._fit(self.specs[0], self._training_data(self._intervals), now, None, "initial model")
            if record is not None:
                self.registry.promote(record.id, now, "initial model")
                self._since_refit = 0
                return GovernanceDecision(now, RevisionAction.UPDATE, record.id, reason="initial model")
        return GovernanceDecision(now, RevisionAction.REQUEST_EVIDENCE, None, reason="not enough data for a first model")

    def _refit(self, now: int, diagnosis: Diagnosis) -> GovernanceDecision | None:
        """A new version of the serving model on data from its own regime."""
        serving = self.registry.serving
        data = self._with_older(self._training_data(self._intervals), self._older, self._spec_of[serving.id])
        if diagnosis.pattern is ErrorPattern.TRANSIENT_NOISE:
            # Do not learn from the disturbance itself.
            data = [t for t in data if t.time < diagnosis.onset_time or t.time > now - self.diagnostics.recent]
        record = self._fit(self._spec_of[serving.id], data, now, serving.id, "refit on in-regime data")
        self._since_refit = 0
        if record is None:
            return None
        self.registry.promote(record.id, now, "refit", supersede=True)
        self._regime_of[record.id] = (_own_intervals(data, self._older), self._older)
        previously, self._on_older = self._on_older, self._answered_by_older(data)
        return GovernanceDecision(now, RevisionAction.UPDATE, record.id, diagnosis, reason="refit on in-regime data",
                                  overturned=frozenset(previously - self._on_older))

    # -- challenges ----------------------------------------------------

    def _open_challenge(self, now: int, diagnosis: Diagnosis) -> GovernanceDecision:
        serving = self.registry.serving
        self.registry.set_status(serving.id, ModelStatus.DEGRADED, now, diagnosis.pattern.value)
        self._challenge = _Challenge(diagnosis.onset_time, diagnosis, self._data_before(diagnosis))
        if self.config.recall_retired:
            retired = self.registry.records(ModelStatus.RETIRED)
            retired.sort(key=lambda r: r.status_history[-1][0], reverse=True)
            for record in retired[:self.config.max_recalled]:
                challenger = _Challenger(record, self._spec_of[record.id], recalled=True)
                # A retired model was fitted before the onset, so data since then is new to it.
                for t in self._log[bisect_left(self._times, diagnosis.onset_time):]:
                    self._score(challenger, t, self.predict(t.state, t.action))
                self._challenge.challengers.append(challenger)
        self._train_challengers(now)
        self._update_suspension()
        settled = self._settle(now)
        if settled is not None:
            return settled
        action = RevisionAction.SUSPEND if self.suspended else RevisionAction.TRAIN_CHALLENGER
        return GovernanceDecision(now, action, serving.id, diagnosis, reason=f"challenge opened: {diagnosis.pattern.value}")

    def _train_challengers(self, now: int) -> None:
        """Refits each fresh challenger on the data since onset. Its
        evidence carries over, because every outcome was scored by the
        version that existed before that outcome was seen."""
        challenge = self._challenge
        start = 0 if challenge.diagnosis.pattern is ErrorPattern.MISSPECIFICATION else challenge.onset
        recent = self._training_data([(start, None)])
        for spec in self.specs:
            data = self._with_older(recent, challenge.older, spec)
            old = next((c for c in challenge.challengers if not c.recalled and c.spec is spec), None)
            record = self._fit(spec, data, now, old.record.id if old else self._serving_id,
                               f"challenger after {challenge.diagnosis.pattern.value}")
            if record is None:
                continue
            if old is None:
                challenge.challengers.append(_Challenger(record, spec, recalled=False, data=data))
            else:
                self.registry.set_status(old.record.id, ModelStatus.REJECTED, now, "replaced by a newer refit")
                old.record, old.data = record, data

    def _score_challengers(self, transition: Transition, incumbent: Prediction) -> None:
        challenge = self._challenge
        if challenge is None:
            return
        if transition.time < challenge.onset and challenge.diagnosis.pattern is not ErrorPattern.MISSPECIFICATION:
            return  # late news from before the suspected change
        challenge.outcomes += 1
        for challenger in self._challenge.challengers:
            self._score(challenger, transition, incumbent)

    def _score(self, challenger: _Challenger, t: Transition, incumbent: Prediction | None) -> None:
        """Adds one outcome's log likelihood ratio. Both means are scored
        under one shared sigma, so a challenger cannot win merely by
        claiming to be less certain. If *both* models' errors exceed that
        sigma the noise itself has grown, and the larger scale is used;
        otherwise a burst of noise would look like strong evidence."""
        if incumbent is None or t.action not in challenger.record.model.known_actions():
            return
        rival = challenger.record.model.predict_distribution(t.state, t.action)
        own, theirs = (t.next_state - rival.mean) ** 2, (t.next_state - incumbent.mean) ** 2
        challenger.evaluations += 1
        challenger.own_squared_error += own
        challenger.incumbent_squared_error += theirs
        observed = min(challenger.own_squared_error, challenger.incumbent_squared_error) / challenger.evaluations
        variance = max(rival.total_sigma ** 2, incumbent.total_sigma ** 2, observed)
        challenger.log_evidence += (theirs - own) / (2 * variance)

    def _continue_challenge(self, now: int) -> GovernanceDecision:
        settled = self._settle(now)
        if settled is not None:
            return settled
        challenge = self._challenge
        if challenge.outcomes >= self.config.max_challenge_evaluations:
            return self._close_challenge(now)
        self._train_challengers(now)
        self._update_suspension()
        if self.suspended:
            return GovernanceDecision(now, RevisionAction.SUSPEND, self._serving_id, challenge.diagnosis,
                                      reason="predictions are far outside their claimed error")
        action = RevisionAction.TRAIN_CHALLENGER if challenge.challengers else RevisionAction.REQUEST_EVIDENCE
        return GovernanceDecision(now, action, self._serving_id, challenge.diagnosis, reason="challenge still undecided")

    def _settle(self, now: int) -> GovernanceDecision | None:
        """Promotes the best-supported challenger if its evidence suffices."""
        challenge = self._challenge
        eligible = [c for c in challenge.challengers if c.evaluations >= self.config.min_challenge_evaluations]
        if not eligible:
            return None
        best = max(eligible, key=lambda c: c.log_evidence)
        threshold = math.log(len(challenge.challengers) / self.config.alpha) if self.config.require_evidence else 0.0
        if best.log_evidence <= threshold or not self._worth_it(best, now):
            return None
        outgoing = self._serving_id
        self.registry.evaluate(best.record.id, now, {"log_evidence": best.log_evidence, "n": best.evaluations},
                               f"challenge against {outgoing}")
        self._reject_losers(best, now)
        start = 0 if challenge.diagnosis.pattern is ErrorPattern.MISSPECIFICATION else challenge.onset
        if best.recalled:
            # Its own old data plus everything since the change back.
            own, self._older = self._regime_of.get(best.record.id, (best.record.training_data.intervals, {}))
            self._intervals = [*own, (start, None)]
            self.registry.rollback(now, "recalled for a returning regime", to=best.record.id)
        else:
            self._intervals, self._older = [(start, None)], challenge.older
            self._regime_of[best.record.id] = (_own_intervals(best.data, self._older), self._older)
            self.registry.promote(best.record.id, now, "challenger outpredicted the incumbent")
        self.revised = True
        self._on_older = self._answered_by_older(best.data)  # empty data if recalled
        self._residuals, self._predictions = [], []
        self._challenge = None
        self.suspended = False
        self._since_refit = 0
        action = RevisionAction.ROLLBACK if best.recalled else RevisionAction.SWITCH
        return GovernanceDecision(now, action, best.record.id, challenge.diagnosis, best.log_evidence,
                                  f"replaced {outgoing} on likelihood evidence")

    def _worth_it(self, challenger: _Challenger, now: int) -> bool:
        if self.value is None:
            return True
        model, actions = challenger.record.model, self._coverage()
        known = model.known_actions()
        forecasts = []
        for t in self._log[-50:]:
            incumbent = {a: self.predict(t.state, a).mean for a in actions}
            forecasts.append((incumbent, {a: model.predict(t.state, a) if a in known else m
                                          for a, m in incumbent.items()}))
        return self.value.net(now, challenger.log_evidence, len(self._challenge.challengers), forecasts) > 0

    def _close_challenge(self, now: int) -> GovernanceDecision:
        """No challenger earned promotion: reinstate the incumbent."""
        diagnosis = self._challenge.diagnosis
        self._reject_losers(None, now)
        self._challenge = None
        self.suspended = False
        self._cooldown = self.config.cooldown
        self._residuals, self._predictions = [], []
        self.registry.set_status(self._serving_id, ModelStatus.ACTIVE, now, "no challenger was better")
        return GovernanceDecision(now, RevisionAction.RETAIN, self._serving_id, diagnosis,
                                  reason="no challenger was demonstrably better")

    def _reject_losers(self, winner: _Challenger | None, now: int) -> None:
        for c in self._challenge.challengers:
            if c is not winner and not c.recalled:
                self.registry.set_status(c.record.id, ModelStatus.REJECTED, now, "did not outpredict the incumbent")

    def _update_suspension(self) -> None:
        limit, recent = self.config.suspend_mean_z2, self._residuals[-self.diagnostics.recent:]
        self.suspended = (limit is not None and len(recent) >= self.diagnostics.recent // 2
                          and sum(r.z ** 2 for r in recent) / len(recent) > limit
                          and self._errors_are_consistent())

    def _errors_are_consistent(self) -> bool:
        """Large errors alone may only mean that the noise has grown."""
        if self.config.suspend_alpha is None:
            return True
        since = [r for r in self._residuals if r.time >= self._challenge.onset]
        return consistent_error_p_value(since) < self.config.suspend_alpha

    # -- helpers -------------------------------------------------------

    @property
    def _serving_id(self) -> str | None:
        serving = self.registry.serving
        return serving.id if serving is not None else None

    def _coverage(self) -> dict[Hashable, ModelRecord]:
        """Which model answers for each action: the serving one, or its
        nearest ancestor that knows the action. A young model therefore
        does not force the agent back to random exploration."""
        serving = self.registry.serving
        if serving is None:
            return {}
        if self._covered_by[0] != serving.id:
            coverage: dict[Hashable, ModelRecord] = {}
            for record in self.registry.lineage(serving.id):
                for action in record.model.known_actions():
                    coverage.setdefault(action, record)
            self._covered_by = (serving.id, coverage)
        return self._covered_by[1]

    def _training_data(self, intervals: Sequence[tuple[int, int | None]]) -> list[Transition]:
        """The most recent logged transitions inside `intervals`."""
        picked: set[int] = set()
        for start, end in intervals:
            low = bisect_left(self._times, start)
            high = len(self._times) if end is None else bisect_left(self._times, end + 1)
            picked.update(range(low, high))
        return [self._log[i] for i in sorted(picked)[-self.config.max_training_samples:]]

    def _data_before(self, diagnosis: Diagnosis) -> Older:
        """What the incumbent was trained on, up to the suspected change."""
        if self.config.local_alpha is None or diagnosis.pattern is ErrorPattern.MISSPECIFICATION:
            return {}
        spec = self._spec_of[self._serving_id]
        data = self._with_older(self._training_data(self._intervals), self._older, spec)
        return by_action([t for t in data if t.time < diagnosis.onset_time])

    def _with_older(self, recent: list[Transition], older: Older, spec: ModelSpec) -> list[Transition]:
        """Adds pre-change data for the actions it still describes. Asked
        again at every fit, so more evidence can overturn the answer."""
        if not older:
            return recent
        sigma = self.registry.serving.model.noise_sigma
        kept = still_valid(older, by_action(recent), spec.form, sigma, self.config.local_alpha)
        return sorted([*recent, *(t for a in kept for t in older[a])], key=lambda t: t.time)

    def _answered_by_older(self, data: Sequence[Transition]) -> set[Hashable]:
        """Actions the serving model, trained on `data`, answers for with
        help from before the change: by inheritance or by pooling."""
        used = {id(t) for t in data}
        pooled = {a for a, ts in self._older.items() if ts and id(ts[0]) in used}
        return pooled | {a for a, record in self._coverage().items() if record.id != self._serving_id}

    def _fit(self, spec: ModelSpec, data: list[Transition], now: int, parent_id: str | None,
             reason: str) -> ModelRecord | None:
        self.rows_fitted += len(data)
        model = ProbabilisticDynamicsModel.fit(data, spec.form)
        if model is None:
            return None
        record = self.registry.register(model, spec.form.value, _reference(data), now,
                                        tuple(a.value for a in spec.assumptions), parent_id, reason)
        self._spec_of[record.id] = spec
        return record


def _reference(data: Sequence[Transition]) -> DataReference:
    """Collapses transition times into intervals, splitting at gaps of
    more than 100 steps (a different regime's data lies between)."""
    intervals: list[tuple[int, int]] = []
    for t in data:
        if intervals and t.time - intervals[-1][1] <= 100:
            intervals[-1] = (intervals[-1][0], t.time)
        else:
            intervals.append((t.time, t.time))
    return DataReference(tuple(intervals), len(data))


def _own_intervals(data: Sequence[Transition], older: Older) -> tuple[tuple[int, int], ...]:
    """When the part of `data` that was not pooled from `older` was logged."""
    pooled = {id(t) for ts in older.values() for t in ts}
    return _reference([t for t in data if id(t) not in pooled]).intervals


def action_counts(governor: AdaptiveModelGovernor) -> dict[str, int]:
    """How often each revision action was chosen."""
    return dict(Counter(d.action.value for d in governor.decisions))
