"""`AdaptiveAgent`: the closed Phase 7 loop (docs/phase7-agency.md).

OBSERVE -> REPRESENT -> RECALL -> REASON -> PREDICT -> PLAN -> ACT, then,
whenever feedback arrives (possibly late, possibly never), LEARN.

Every stage is an injected component and most already existed:
`ObservationStore`, `StateHistory`, `RecedingHorizonPlanner`, any
`PersistentStore`, `EventStore`. This class only sequences them and keeps
each stage's output in its own record type, so what was observed, what
was inferred, what was predicted, what was decided and what actually
happened stay distinguishable afterwards.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Sequence

from transintelligence.core.common import new_id
from transintelligence.core.events import Event, EventStore
from transintelligence.core.observations import Observation, ObservationStore
from transintelligence.core.states import State, StateHistory
from transintelligence.memory.base import InMemoryStore
from transintelligence.planning import RecedingHorizonPlanner
from transintelligence.prediction import Prediction, Transition
from transintelligence.storage import PersistentStore
from .actions import ActionRequest, ExecutionResult, ExecutionStatus, GuardedExecutor
from .interfaces import (
    ActionValues, Finding, Investigator, ModelManager, ModelUpdate, Perceiver, Probe, ReasoningComponent, ReasoningContext,
)


@dataclass(frozen=True)
class LatestValuePerceiver:
    """Builds a `State` keyed `"entity.property"`. Values not observed
    this step are carried forward, and `metadata` records which were
    observed and which were not."""

    subject_id: str = "world"

    def perceive(self, observations: Sequence[Observation], previous: State | None) -> State:
        fresh = {f"{o.entity_id}.{o.property_name}": o.value for o in observations}
        old = previous.values if previous is not None else {}
        metadata = {"observed": tuple(sorted(fresh)), "carried_forward": tuple(sorted(set(old) - set(fresh)))}
        values = {**old, **fresh}
        if previous is None:
            return State(self.subject_id, values, metadata=metadata)
        return previous.transition_to(values, **metadata)


@dataclass(frozen=True)
class Decision:
    id: str
    time: int
    state_id: str
    state_value: float
    action: Hashable | None  # None: every candidate was rejected, so the agent abstained
    kind: str                # "exploit" | "explore" | "investigate" | "abstain"
    justification: str
    prediction: Prediction | None = None
    candidates: tuple[tuple[Hashable, Prediction, float], ...] = ()  # (action, prediction, utility)
    findings: tuple[Finding, ...] = ()
    rejected: tuple[tuple[Hashable, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class Outcome:
    """What was observed after a decision, next to what was predicted."""

    decision_id: str
    observed_value: float
    prediction_error: float | None
    update: ModelUpdate


@dataclass(frozen=True)
class AgentCycle:
    state: State
    decision: Decision
    execution: ExecutionResult | None


class AdaptiveAgent:
    """`encoder` maps a `State` to the scalar the dynamics models work on
    (the models in `world_models/` are scalar-state). `score_fn` is the
    objective over that scalar. `irreversible_actions` are passed to the
    executor flagged as such, and denied there without an approver.
    `values`, if given, judges actions instead of `score_fn`, `depth` and
    `beam_width`: use it where actions have a price or lasting effects."""

    def __init__(self, *, actions: Sequence[Hashable], encoder: Callable[[State], float],
                 score_fn: Callable[[float], float], models: ModelManager, executor: GuardedExecutor,
                 perceiver: Perceiver | None = None, reasoners: Sequence[ReasoningComponent] = (),
                 investigator: Investigator | None = None, memory: PersistentStore | None = None,
                 recall: Callable[[State, PersistentStore], Sequence[Any]] | None = None,
                 events: EventStore | None = None, depth: int = 1, beam_width: int | None = None,
                 values: ActionValues | None = None,
                 irreversible_actions: frozenset[Hashable] = frozenset(),
                 rng: random.Random | None = None, agent_id: str = "adaptive_agent") -> None:
        if not actions:
            raise ValueError("an agent needs at least one action")
        self.actions = tuple(actions)
        self.encoder = encoder
        self.score_fn = score_fn
        self.models = models
        self.executor = executor
        self.perceiver = perceiver or LatestValuePerceiver()
        self.reasoners = tuple(reasoners)
        self.investigator = investigator
        self.memory = memory if memory is not None else InMemoryStore()
        self.recall = recall
        self.events = events
        self.depth = depth
        self.beam_width = beam_width
        self.values = values
        self.irreversible_actions = irreversible_actions
        self.rng = rng or random.Random(0)
        self.agent_id = agent_id
        self.observations = ObservationStore()
        self.history = StateHistory()
        self.time = 0
        self._awaiting: dict[str, Decision] = {}

    # -- observe .. act ------------------------------------------------

    def step(self, observations: Sequence[Observation]) -> AgentCycle:
        for observation in observations:
            self.observations.add(observation)
        previous = self.history.states[-1] if self.history.states else None
        state = self.perceiver.perceive(observations, previous)
        self.history.add(state)

        recalled = tuple(self.recall(state, self.memory)) if self.recall is not None else ()
        context = ReasoningContext(state, self.history, recalled)
        findings = tuple(f for r in self.reasoners if r.applicable(context)
                         for f in (r.run(context),) if f is not None)

        decision, execution = self._decide_and_act(state, findings)
        self.memory.store(decision, tags=("decision", decision.kind))
        self.time += 1
        if execution is not None and execution.status is ExecutionStatus.EXECUTED:
            self._awaiting[decision.id] = decision
        elif execution is None or execution.status is not ExecutionStatus.DRY_RUN:
            self._record_event("action_not_executed", decision.justification, decision.id)
        return AgentCycle(state, decision, execution)

    def _decide_and_act(self, state: State, findings: tuple[Finding, ...]) -> tuple[Decision, ExecutionResult | None]:
        """Drops each rejected action and chooses again among the rest."""
        value = self.encoder(state)
        if self.values is not None and self.models.reliable() and set(self.actions) <= self.models.known_actions():
            self.values.prepare(self.models, self.actions, self.time)
        probe = (self.investigator.propose(value, self.models, self.actions, self.time)
                 if self.investigator is not None else None)
        available = self.actions
        rejected: list[tuple[Hashable, tuple[str, ...]]] = []
        while available:
            action, kind, why, candidates = self._choose(value, available, probe)
            prediction = self.models.predict(value, action)
            request = ActionRequest(action, value, prediction, action not in self.irreversible_actions, why)
            result = self.executor.execute(request)  # validates first, exactly once
            if result.status is not ExecutionStatus.REJECTED:
                decision = Decision(new_id("dec"), self.time, state.id, value, action, kind, why, prediction,
                                    candidates, findings, tuple(rejected))
                return decision, result
            rejected.append((action, result.issues))
            available = tuple(a for a in available if a != action)
        return Decision(new_id("dec"), self.time, state.id, value, None, "abstain", "every action was rejected",
                        findings=findings, rejected=tuple(rejected)), None

    def _choose(self, value: float, available: tuple[Hashable, ...], probe: Probe | None):
        if probe is not None and probe.action in available:
            return probe.action, "investigate", probe.reason, ()
        known = self.models.known_actions()
        if not self.models.reliable():
            return self.rng.choice(available), "explore", "no reliable model is available", ()
        if any(a not in known for a in available):
            return self.rng.choice(available), "explore", "some actions have never been modelled", ()

        def transition(s: float | Prediction, a: Hashable) -> Prediction:
            return self.models.predict(s.mean if isinstance(s, Prediction) else s, a)

        def utility(p: Prediction) -> float:
            return self.score_fn(p.mean) if self.values is None else self.values.worth(p)

        candidates = tuple((a, p, utility(p)) for a in available for p in (transition(value, a),))
        if self.values is not None:
            return max(candidates, key=lambda c: c[2])[0], "exploit", "best expected reward from here on", candidates
        if self.depth == 1:
            action = max(candidates, key=lambda c: c[2])[0]
        else:
            action = RecedingHorizonPlanner(available).choose_action(
                value, transition, utility, self.depth, self.beam_width)
        return action, "exploit", f"best predicted outcome at lookahead {self.depth}", candidates

    # -- learn ---------------------------------------------------------

    def receive_feedback(self, decision_id: str, observed_value: float,
                         observations: Sequence[Observation] = ()) -> Outcome:
        """Closes the loop for one earlier decision. Only an action that
        really executed can be learned from, and only once."""
        decision = self._awaiting.pop(decision_id, None)
        if decision is None:
            raise KeyError(f"decision {decision_id!r} is not awaiting feedback")
        for observation in observations:
            self.observations.add(observation)
        error = observed_value - decision.prediction.mean if decision.prediction is not None else None
        transition = Transition(decision.state_value, decision.action, observed_value, decision.time)
        if self.investigator is not None:
            self.investigator.observe(decision.prediction, transition)
        update = self.models.observe(transition)
        if update.changed and self.investigator is not None:
            self.investigator.revised(self.models, self.actions, self.time)
        outcome = Outcome(decision.id, observed_value, error, update)
        self.memory.store(outcome, tags=("outcome",))
        if update.changed:
            self._record_event("model_revision", update.reason, decision.id)
        return outcome

    @property
    def awaiting_feedback(self) -> tuple[str, ...]:
        return tuple(self._awaiting)

    def _record_event(self, event_type: str, description: str, cause: str) -> None:
        if self.events is not None:
            self.events.add(Event(self.agent_id, event_type, description=description, caused_by=(cause,),
                                  metadata={"time": self.time}))
