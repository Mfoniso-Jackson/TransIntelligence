import pytest

from experiments.exp21_adaptive_model_revision import run as exp21
from experiments.exp28_self_model.run import CONDITIONS, make, register


@pytest.fixture
def registered():
    scenarios, choose = dict(exp21.SCENARIOS), exp21.choose
    register()
    yield
    exp21.SCENARIOS.clear()
    exp21.SCENARIOS.update(scenarios)
    exp21.choose = choose


def test_the_decision_rule_is_unchanged_without_an_investigator(registered):
    ours = exp21.simulate(make(), "abrupt_severe", 0.0, 1000)
    exp21.choose = exp21.choose.__globals__["_greedy"]
    theirs = exp21.simulate(make(), "abrupt_severe", 0.0, 1000)
    assert {k: v for k, v in ours.items() if v == v} == {k: v for k, v in theirs.items() if v == v}


def test_policies_retry_after_a_change_and_not_without_one(registered):
    for policy in ("self_model", "recheck_3"):
        assert exp21.simulate(CONDITIONS[policy], "stationary", 0.0, 1000)["cold_start_trials"] == 0
        assert exp21.simulate(CONDITIONS[policy], "abrupt_mild", 0.3, 1000)["cold_start_trials"] > 0
