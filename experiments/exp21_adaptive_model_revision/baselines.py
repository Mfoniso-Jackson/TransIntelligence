"""Experiment 21's comparison conditions. Each implements the kernel's
`ModelManager` protocol, so every condition shares one decision rule and
differs only in how it manages its model."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from transintelligence.agents import ModelUpdate, RefittingModelManager
from transintelligence.core.states import State, StateHistory
from transintelligence.prediction import Transition
from transintelligence.reasoning.temporal import CUSUMTemporalReasoner
from transintelligence.world_models import FunctionalForm, ProbabilisticDynamicsModel

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class HardResetManager(RefittingModelManager):
    """Condition C. Experiments 13/19's mechanism: CUSUM on signed
    residuals; on a detection, discard everything before it. With the
    defaults it calibrates as those experiments did. `monitoring_signal.py`
    shows that is a handicap, so a version is also evaluated that skips
    the first `settle` residuals after each (re)start and calibrates on
    more of them."""

    CHECK_INTERVAL = 20

    def __init__(self, form: FunctionalForm, burn_in: int = 30, settle: int = 0) -> None:
        super().__init__(form)
        self.reasoner = CUSUMTemporalReasoner(burn_in)
        self.settle = self._to_skip = settle
        self.residuals: list[State] = []
        self.reset_from = 0
        self.seen = 0

    def observe(self, transition: Transition) -> ModelUpdate:
        prediction = self.predict(transition.state, transition.action)
        if prediction is not None and self._to_skip > 0:
            self._to_skip -= 1
        elif prediction is not None:
            self.residuals.append(State("residual", {"r": transition.next_state - prediction.mean},
                                        T0 + timedelta(seconds=transition.time), id=""))
        update = super().observe(transition)
        self.seen += 1
        if self.seen % self.CHECK_INTERVAL == 0 and len(self.residuals) >= self.reasoner.burn_in + 5:
            changes = self.reasoner.change_points(StateHistory(self.residuals), "r")
            latest = int((max(changes) - T0).total_seconds()) if changes else 0
            if latest > self.reset_from:
                self.reset_to(latest)
                return ModelUpdate("reset", reason="CUSUM detection", changed=True)
        return update

    def reset_to(self, time: int) -> None:
        self.reset_from = time
        self.transitions = deque(t for t in self.transitions if t.time >= time)
        self.residuals = [s for s in self.residuals if s.timestamp >= T0 + timedelta(seconds=time)] if not self.settle else []
        self._to_skip = self.settle
        self._refit()


class OracleResetManager(RefittingModelManager):
    """Reference, not a competitor: hard reset at the true change times."""

    def __init__(self, form: FunctionalForm, change_points: tuple[int, ...]) -> None:
        super().__init__(form)
        self.pending = list(change_points)

    def observe(self, transition: Transition) -> ModelUpdate:
        update = super().observe(transition)
        if self.pending and transition.time >= self.pending[0]:
            start = self.pending.pop(0)
            self.transitions = deque(t for t in self.transitions if t.time >= start)
            self._refit()
            return ModelUpdate("reset", reason="told of the change", changed=True)
        return update


class ParallelChallengerManager(RefittingModelManager):
    """Condition D. A challenger trained on the most recent `recent`
    outcomes always runs alongside the incumbent, and replaces it
    whenever its mean squared error over the last `COMPARE` outcomes is
    lower. Both are scored before learning from each outcome."""

    COMPARE = 30
    CHECK_INTERVAL = 10

    def __init__(self, form: FunctionalForm, recent: int) -> None:
        super().__init__(form)
        self.recent = recent
        self.challenger: ProbabilisticDynamicsModel | None = None
        self.scores: deque[tuple[float, float]] = deque(maxlen=self.COMPARE)
        self.seen = 0

    def observe(self, transition: Transition) -> ModelUpdate:
        own = self.predict(transition.state, transition.action)
        if own is not None and self.challenger is not None and transition.action in self.challenger.known_actions():
            rival = self.challenger.predict(transition.state, transition.action)
            self.scores.append(((transition.next_state - own.mean) ** 2, (transition.next_state - rival) ** 2))
        update = super().observe(transition)
        self.seen += 1
        if self.seen % self.CHECK_INTERVAL:
            return update
        window = list(self.transitions)[-self.recent:]
        if len(self.scores) == self.COMPARE and sum(o - r for o, r in self.scores) > 0:
            self.transitions = deque(window)
            self._refit()
            self.scores.clear()
            self.challenger = None
            return ModelUpdate("switch", reason="challenger had lower recent error", changed=True)
        if len(self.transitions) > self.recent:
            self.rows_fitted += len(window)
            self.challenger = ProbabilisticDynamicsModel.fit(window, self.form)
        return update
