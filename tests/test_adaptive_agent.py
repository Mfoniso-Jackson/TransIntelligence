"""Phase 7: AdaptiveAgent, the action boundary, and the refitting learner."""
import random

import pytest

from environments.transworld import NUDGES, ResourceControlEnv
from transintelligence.agents import (
    ActionRequest, ActionValidator, AdaptiveAgent, ExecutionStatus, Finding, GuardedExecutor, PredicateConstraint,
    ModelUpdate, Probe, RefittingModelManager,
)
from transintelligence.core.events import EventStore
from transintelligence.core.observations import Observation
from transintelligence.prediction import Transition
from transintelligence.storage import SQLiteMemoryStore
from transintelligence.world_models import FunctionalForm, LinearDynamicsModel, ProbabilisticDynamicsModel

ACTIONS = tuple(NUDGES)


def level(value):
    return [Observation("tank", "level", value, "sensor")]


def make_agent(backend=lambda action: action, **kwargs):
    defaults = dict(actions=ACTIONS, encoder=lambda s: s.values["tank.level"], score_fn=lambda x: -x * x,
                    models=RefittingModelManager(), executor=GuardedExecutor(backend))
    return AdaptiveAgent(**{**defaults, **kwargs})


def trained_manager(n=240, seed=0):
    rng = random.Random(seed)
    manager = RefittingModelManager()
    for t in range(n):
        s, a = rng.uniform(-5, 5), rng.choice(ACTIONS)
        manager.observe(Transition(s, a, s + NUDGES[a] + rng.gauss(0, 0.3), t))
    return manager


# -- probabilistic model ----------------------------------------------------

def test_probabilistic_model_matches_the_existing_point_model_exactly():
    data = list(trained_manager().transitions)
    ours = ProbabilisticDynamicsModel.fit(data)
    existing = LinearDynamicsModel.fit([(t.state, t.action, t.next_state) for t in data])
    assert ours.point_model.coefficients == existing.coefficients
    assert ours.noise_sigma == pytest.approx(0.3, abs=0.05)


def test_epistemic_uncertainty_shrinks_with_data_but_aleatoric_does_not():
    small = trained_manager(80).predict(1.0, "tiny_up")
    large = trained_manager(2000).predict(1.0, "tiny_up")
    assert large.epistemic_sigma < small.epistemic_sigma / 2
    assert large.aleatoric_sigma == pytest.approx(0.3, abs=0.03)


def test_too_little_data_yields_no_model_rather_than_a_zero_noise_one():
    data = [Transition(float(i), "a", float(i)) for i in range(3)]
    assert ProbabilisticDynamicsModel.fit(data, FunctionalForm.LINEAR) is None
    assert ProbabilisticDynamicsModel.fit([]) is None


# -- closed loop ------------------------------------------------------------

def run_loop(agent, env, trials):
    rewards = []
    for _ in range(trials):
        info = env.observe()
        cycle = agent.step(level(info.state))
        agent.receive_feedback(cycle.decision.id, cycle.execution.output.next_state)
        rewards.append(cycle.execution.output.reward)
    return rewards


def test_the_loop_learns_from_its_own_feedback():
    env = ResourceControlEnv(seed=3)
    agent = make_agent(executor=GuardedExecutor(env.step), rng=random.Random(1))
    rewards = run_loop(agent, env, 600)
    assert sum(rewards[-200:]) / 200 > sum(rewards[:40]) / 40 + 1.0
    kinds = [r.content.kind for r in agent.memory.retrieve("decision")]
    assert kinds[0] == "explore" and kinds[-1] == "exploit"


def test_observed_inferred_predicted_and_actual_are_recorded_separately():
    class Trend:
        name = "trend"
        def applicable(self, context): return len(context.history.states) >= 2
        def run(self, context): return Finding(self.name, "rising", 0.6)

    agent = make_agent(models=trained_manager(), reasoners=[Trend()])
    assert agent.step(level(1.0)).decision.findings == ()  # not applicable yet, so not run
    cycle = agent.step(level(2.0))
    assert cycle.decision.findings[0].component == "trend"
    assert "rising" not in cycle.state.values.values()
    outcome = agent.receive_feedback(cycle.decision.id, 0.5)
    assert outcome.prediction_error == pytest.approx(0.5 - cycle.decision.prediction.mean)
    assert len(cycle.decision.candidates) == len(ACTIONS)


def test_perceiver_marks_values_it_did_not_observe():
    agent = make_agent()
    agent.step(level(1.0) + [Observation("valve", "open", 1.0, "sensor")])
    state = agent.step(level(2.0)).state
    assert state.values == {"tank.level": 2.0, "valve.open": 1.0}
    assert state.metadata["carried_forward"] == ("valve.open",)


def test_feedback_may_arrive_late_and_out_of_order_but_only_once():
    agent = make_agent()
    first, second = (agent.step(level(v)).decision.id for v in (1.0, 2.0))
    agent.receive_feedback(second, 0.0)
    assert agent.awaiting_feedback == (first,)
    agent.receive_feedback(first, 0.0)
    with pytest.raises(KeyError):
        agent.receive_feedback(first, 0.0)


def test_loop_persists_through_the_existing_sqlite_store():
    memory = SQLiteMemoryStore()
    agent = make_agent(memory=memory)
    cycle = agent.step(level(1.0))
    agent.receive_feedback(cycle.decision.id, 0.2)
    assert memory.retrieve("decision")[0].content == cycle.decision
    assert memory.retrieve("outcome")[0].content.observed_value == 0.2


def test_multi_step_planning_uses_the_existing_planner():
    agent = make_agent(models=trained_manager(), depth=2)
    assert agent.step(level(4.0)).decision.action == "large_down"


def test_an_investigator_can_override_exploitation():
    class AlwaysProbe:
        def propose(self, state, models, actions, time): return Probe("tiny_up", "check tiny_up")
        def observe(self, prediction, transition): pass
        def revised(self, models, actions, time): pass
    decision = make_agent(models=trained_manager(), investigator=AlwaysProbe()).step(level(4.0)).decision
    assert (decision.action, decision.kind) == ("tiny_up", "investigate")


# -- action safety ----------------------------------------------------------

def test_rejected_best_action_falls_through_to_the_next_best():
    called = []
    validator = ActionValidator(constraints=(PredicateConstraint("no large", lambda r: "large" not in r.action),))
    agent = make_agent(models=trained_manager(), executor=GuardedExecutor(called.append, validator))
    decision = agent.step(level(4.0)).decision
    assert decision.action == "small_down"
    assert decision.rejected[0][0] == "large_down"
    assert called == ["small_down"]


def test_agent_abstains_when_nothing_is_allowed():
    called, events = [], EventStore()
    agent = make_agent(executor=GuardedExecutor(called.append, ActionValidator(frozenset())), events=events)
    cycle = agent.step(level(4.0))
    assert cycle.decision.action is None and cycle.execution is None
    assert called == [] and agent.awaiting_feedback == ()
    assert events.sequence_for("adaptive_agent")[0].event_type == "action_not_executed"


def test_irreversible_action_needs_an_explicit_approver():
    called = []
    request = ActionRequest("delete", 0.0, reversible=False)
    assert GuardedExecutor(called.append).execute(request).status is ExecutionStatus.REJECTED
    assert called == []
    approved = GuardedExecutor(called.append, ActionValidator(approver=lambda r: True))
    assert approved.execute(request).status is ExecutionStatus.EXECUTED


def test_agent_never_executes_its_irreversible_actions_unapproved():
    called = []
    agent = make_agent(called.append, models=trained_manager(), irreversible_actions=frozenset({"large_down"}))
    assert agent.step(level(4.0)).decision.action == "small_down"
    assert called == ["small_down"]


def test_approver_is_asked_once_per_action():
    asked = []
    validator = ActionValidator(approver=lambda r: asked.append(r.action) or True)
    agent = make_agent(models=trained_manager(), executor=GuardedExecutor(lambda a: a, validator),
                       irreversible_actions=frozenset(ACTIONS))
    agent.step(level(4.0))
    assert asked == ["large_down"]


def test_dry_run_touches_nothing_and_cannot_be_learned_from():
    called = []
    agent = make_agent(executor=GuardedExecutor(called.append, dry_run=True))
    cycle = agent.step(level(1.0))
    assert cycle.execution.status is ExecutionStatus.DRY_RUN and called == []
    with pytest.raises(KeyError):
        agent.receive_feedback(cycle.decision.id, 1.0)


def test_backend_failure_is_recorded_and_the_agent_keeps_going():
    def broken(action):
        raise RuntimeError("valve stuck")
    events = EventStore()
    agent = make_agent(broken, events=events)
    cycle = agent.step(level(1.0))
    assert cycle.execution.status is ExecutionStatus.FAILED
    assert "valve stuck" in cycle.execution.issues[0]
    assert agent.awaiting_feedback == ()
    assert len(events.sequence_for("adaptive_agent")) == 1
    agent.step(level(1.0))


def test_the_investigator_is_told_when_another_model_takes_over():
    class Recorder:
        def __init__(self): self.calls = []
        def propose(self, state, models, actions, time): return None
        def observe(self, prediction, transition): self.calls.append("observe")
        def revised(self, models, actions, time): self.calls.append("revised")

    class Replaced(RefittingModelManager):
        def observe(self, transition):
            return ModelUpdate("switch", "new", changed=True)

    recorder = Recorder()
    agent = make_agent(models=Replaced(), investigator=recorder)
    agent.receive_feedback(agent.step(level(1.0)).decision.id, 0.0)
    assert recorder.calls == ["observe", "revised"]
