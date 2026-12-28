import itertools
import random

import pytest

from transintelligence.agents import AdaptiveAgent, GuardedExecutor, RefittingModelManager
from transintelligence.core.observations import Observation
from transintelligence.meta_intelligence import AnswerSource, PlannedInvestigator, PredictedWorth
from transintelligence.planning import LookaheadValues
from transintelligence.prediction import Prediction

EFFECTS = {"wait": (1.0, 1.0), "repair": (0.3, 0.5)}  # slope, intercept
PRICES = {"wait": 0.0, "repair": 4.0}


class Known:
    def __init__(self, noise=0.0):
        self.noise = noise

    def known_actions(self):
        return set(EFFECTS)

    def predict(self, state, action):
        slope, intercept = EFFECTS[action]
        return Prediction(action, slope * state + intercept, self.noise, 0.2)


def reward(action, level):
    return -PRICES[action] - 0.6 * level


def brute_force(state, action, horizon):
    best = None
    for rest in itertools.product(EFFECTS, repeat=horizon - 1):
        x, total = state, 0.0
        for a in (action, *rest):
            x = EFFECTS[a][0] * x + EFFECTS[a][1]
            total += reward(a, x)
        best = total if best is None else max(best, total)
    return best


@pytest.mark.parametrize("horizon", [1, 2, 5])
def test_it_agrees_with_trying_every_plan(horizon):
    values, models = LookaheadValues(reward, horizon, 0.0, 30.0, points=301), Known()
    values.prepare(models, tuple(EFFECTS), 0)
    for state in (1.0, 4.0, 9.0):
        for action in EFFECTS:
            assert values.worth(models.predict(state, action)) == pytest.approx(brute_force(state, action, horizon), abs=0.05)


def test_looking_ahead_pays_for_a_repair_that_greed_refuses():
    models, choice = Known(), {}
    for horizon in (1, 8):
        values = LookaheadValues(reward, horizon, 0.0, 30.0)
        values.prepare(models, tuple(EFFECTS), 0)
        choice[horizon] = max(EFFECTS, key=lambda a: values.worth(models.predict(6.0, a)))
    assert choice == {1: "wait", 8: "repair"}


def test_noise_counts_where_rewards_are_curved():
    values = LookaheadValues(lambda a, y: -y * y, 1, -5.0, 5.0)
    assert values.worth(Prediction("a", 0.0, 2.0)) == pytest.approx(-4.0)


def test_the_table_is_rebuilt_only_when_due():
    values, models = LookaheadValues(reward, 4, 0.0, 30.0, refresh=5), Known()
    values.prepare(models, tuple(EFFECTS), 0)
    table = values.table
    values.prepare(models, tuple(EFFECTS), 4)
    assert values.table is table
    values.prepare(models, tuple(EFFECTS), 5)
    assert values.table is not table


@pytest.mark.parametrize("bad", [dict(horizon=0), dict(low=1.0, high=1.0), dict(points=1), dict(refresh=0)])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        LookaheadValues(**{"reward": reward, "horizon": 2, "low": 0.0, "high": 1.0, **bad})


def test_predicted_worth_scales_uncertainty_by_what_it_matters():
    values = LookaheadValues(reward, 1, 0.0, 30.0)
    seen = PredictedWorth(Known(noise=0.5), values).predict(5.0, "wait")
    assert seen.mean == pytest.approx(-0.6 * 6.0)
    assert seen.epistemic_sigma == pytest.approx(0.6 * 0.2)
    assert seen.aleatoric_sigma == pytest.approx(0.6 * 0.5)


def test_planned_investigator_waits_until_every_action_is_known():
    class Inner:
        def propose(self, state, models, actions, time):
            return models.predict(state, "wait").mean

    investigator = PlannedInvestigator(Inner(), LookaheadValues(reward, 1, 0.0, 30.0))
    assert investigator.propose(5.0, Known(), ("wait", "unknown"), 0) is None
    assert investigator.propose(5.0, Known(), ("wait", "repair"), 0) == pytest.approx(-3.6)


@pytest.mark.parametrize("inherited", [False, True])
def test_predicted_worth_refuses_to_check_inherited_answers(inherited):
    models = Known()
    models.answer_sources = lambda: {"wait": AnswerSource(inherited, ())}
    seen = PredictedWorth(models, LookaheadValues(reward, 1, 0.0, 30.0))
    if inherited:
        with pytest.raises(ValueError, match="inherited"):
            seen.answer_sources()
    else:
        assert set(seen.answer_sources()) == {"wait"}


def test_an_agent_with_values_learns_to_pay_for_repairs():
    level, rng, log = [3.0], random.Random(1), []

    def act(action):
        slope, intercept = EFFECTS[action]
        level[0] = slope * level[0] + intercept + rng.gauss(0.0, 0.1)

    agent = AdaptiveAgent(actions=tuple(EFFECTS), encoder=lambda s: s.values["m.level"], score_fn=lambda x: -x,
                          models=RefittingModelManager(), executor=GuardedExecutor(act),
                          values=LookaheadValues(reward, 8, 0.0, 30.0), rng=random.Random(0))
    pending = None
    for _ in range(200):
        reading = Observation("m", "level", level[0], "gauge")
        if pending is not None:
            agent.receive_feedback(pending, level[0])
        decision = agent.step([reading]).decision
        pending = decision.id
        log.append(decision)
    late = [d for d in log[100:] if d.kind == "exploit"]
    assert {d.action for d in late} == set(EFFECTS)          # it waits, and it repairs
    assert max(d.state_value for d in late) < 12
