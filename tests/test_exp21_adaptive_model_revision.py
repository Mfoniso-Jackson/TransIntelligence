"""Experiment 21's design guarantees, plus small-scale checks of its
main findings (few seeds; the full numbers are in RESULTS.md)."""
import random
from statistics import mean

import pytest

from environments.transworld import NUDGES, RegimeSchedule, ScheduledRegimeEnv
from experiments.exp21_adaptive_model_revision import monitoring_signal
from experiments.exp21_adaptive_model_revision.misspecification import final_form
from experiments.exp21_adaptive_model_revision.run import CONDITIONS, SCENARIOS, choose, simulate
from transintelligence.agents import AdaptiveAgent, GuardedExecutor
from transintelligence.core.observations import Observation
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

FEW = range(4)


def regret(condition, scenario, gamma=0.0, seeds=FEW):
    return mean(simulate(CONDITIONS[condition], scenario, gamma, s)["regret"] for s in seeds)


def test_environment_draws_do_not_depend_on_behaviour():
    a, b = (ScheduledRegimeEnv(SCENARIOS["recurring"][0], 500, 7) for _ in range(2))
    [a.outcome(t, "large_up") for t in range(500)]
    assert (a.states, a.noise, a.feedback) == (b.states, b.noise, b.feedback)


def test_oracle_action_has_zero_regret():
    env = ScheduledRegimeEnv(SCENARIOS["abrupt_severe"][0], 1000, 0, gamma=0.3)
    for t in (10, 900):
        assert min(env.regret(t, a) for a in NUDGES) == 0.0
        assert all(env.regret(t, a) >= 0 for a in NUDGES)


def test_simulation_is_reproducible():
    first, second = (simulate(CONDITIONS["E_governor"], "abrupt_severe", 0.0, 3) for _ in range(2))
    assert str(first) == str(second)


@pytest.mark.parametrize("condition", ["A_never_adapts", "E_governor"])
def test_shared_decision_rule_is_the_agents_own(condition):
    """The experiment loops over managers directly, for speed. Given the
    same manager and random stream, `AdaptiveAgent` acts identically."""
    schedule = RegimeSchedule("flip", lambda t: 1.0 if t < 200 else -1.0, (200,))
    env = ScheduledRegimeEnv(schedule, 400, 0)
    direct, manager, rng = [], CONDITIONS[condition](FunctionalForm.LINEAR, schedule), random.Random(5)
    for t in range(400):
        action, _ = choose(manager, env.states[t], t + 60, rng)  # +60: the agent has no fixed warm-up
        direct.append(action)
        manager.observe(Transition(env.states[t], action, env.outcome(t, action), t))
    agent = AdaptiveAgent(actions=tuple(NUDGES), encoder=lambda s: s.values["x.level"], score_fn=lambda x: -x ** 2,
                          models=CONDITIONS[condition](FunctionalForm.LINEAR, schedule),
                          executor=GuardedExecutor(lambda a: a), rng=random.Random(5))
    through_agent = []
    for t in range(400):
        d = agent.step([Observation("x", "level", env.states[t], "s")]).decision
        through_agent.append(d.action)
        agent.receive_feedback(d.id, env.outcome(t, d.action))
    assert through_agent == direct


def test_governor_beats_resetting_and_never_adapting_on_recurring_regimes():
    governor = regret("E_governor", "recurring")
    assert governor < regret("C_cusum_recalibrated", "recurring") < regret("C_cusum_reset", "recurring")
    assert governor < 0.2 * regret("A_never_adapts", "recurring")


def test_never_adapting_beats_the_governor_on_a_mild_linear_shift():
    """A negative result, kept as a regression test."""
    seeds = range(8)
    assert regret("A_never_adapts", "abrupt_mild", seeds=seeds) < regret("E_governor", "abrupt_mild", seeds=seeds)


def test_governor_matches_never_adapting_when_nothing_changes():
    assert regret("E_governor", "stationary") < 5
    assert sum(simulate(CONDITIONS["E_governor"], "stationary", 0.0, s)["revisions"] for s in FEW) == 0


def test_form_seeking_governor_finds_the_right_form_for_the_right_reason():
    for seed in range(3):
        form, _, diagnosis = final_form(seed, 0.3)
        assert (form, diagnosis) == ("signed_quadratic", "misspecification")


def test_experiment_19s_detector_was_miscalibrated_not_blind():
    rows = [monitoring_signal._job((seed, True, -1.0)) for seed in range(8)]
    shift = monitoring_signal.REGIME_SHIFT_TRIAL
    def misses(label): return sum(r["signed", label] is None for r in rows)
    assert misses("exp19") >= 1 and misses("settled+long") == 0
    assert mean(r["calibration_sd"]["exp19"] for r in rows) > 3 * mean(r["calibration_sd"]["settled+long"] for r in rows)
    assert mean(r["signed", "settled+long"] - shift for r in rows if r["signed", "settled+long"] >= shift) < 20
