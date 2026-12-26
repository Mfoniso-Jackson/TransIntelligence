import pytest

from environments.transworld import NUDGES, IntegratedWorld
from experiments.exp23_integrated_agency.run import N_STEPS, build, run_agent
from transintelligence.agents import ExecutionStatus


@pytest.fixture(scope="module")
def full():
    return run_agent("both", 1000)


def test_the_assembled_agent_infers_the_driver_and_revises_its_models(full):
    assert full["belief_correct_before"] > 0.5
    assert full["switches"] + full["rollbacks"] >= 1


def test_the_assembled_agent_beats_the_one_without_either_capability(full):
    assert full["regret"] < run_agent("neither", 1000)["regret"]


def test_every_part_of_the_loop_leaves_its_own_record():
    world = IntegratedWorld(N_STEPS, 1001)
    agent, inference = build("both", world, 1001)
    pending = None
    for _ in range(320):
        observations = world.observe()
        if pending is not None:
            agent.receive_feedback(pending, observations[0].value)
        cycle = agent.step(observations)
        assert cycle.execution.status is ExecutionStatus.EXECUTED and cycle.decision.action in NUDGES
        pending = cycle.decision.id
    assert len(agent.memory.retrieve("decision")) == 320 and len(agent.memory.retrieve("outcome")) == 319
    assert len(inference.timeline) == 2                     # one inference per 150-step window, not per step
    assert agent.models.registry.serving is not None


def test_the_run_is_deterministic():
    assert run_agent("structure_only", 1002) == run_agent("structure_only", 1002)
