import math
import random

import pytest

from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, ModelSpec, RevisionAction, RevisionValue, still_valid,
)
from transintelligence.meta_intelligence.local_revision import by_action, chi_squared_p_value
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

LINEAR = FunctionalForm.LINEAR
ACTIONS = ("a", "b", "c")


def sample(action, effect, n, start=0, noise=0.3, seed=0):
    rng = random.Random(f"{action}/{start}/{seed}")
    states = [rng.uniform(-3, 3) for _ in range(n)]
    return [Transition(s, action, s + effect + rng.gauss(0, noise), start + i) for i, s in enumerate(states)]


def valid(new, noise=0.3, alpha=0.01):
    old = by_action([t for a in ACTIONS for t in sample(a, 1.0, 60)])
    return still_valid(old, by_action(new), LINEAR, 0.3, alpha)


def test_p_values_match_known_quantiles():
    for x, dof in ((3.841, 1), (5.991, 2), (7.815, 3)):
        assert math.isclose(chi_squared_p_value(x, dof), 0.05, abs_tol=1e-4)
    with pytest.raises(ValueError):
        chi_squared_p_value(1.0, 4)


def test_only_the_changed_action_loses_its_old_data():
    new = sample("a", -1.0, 10, 100) + sample("b", 1.0, 10, 100) + sample("c", 1.0, 10, 100)
    assert valid(new) == {"b", "c"}


def test_a_single_outcome_can_contradict_but_an_unseen_action_is_not_judged():
    assert valid(sample("a", -2.0, 1, 100)) == set()
    assert valid(sample("a", 1.0, 1, 100)) == {"a"}


def test_louder_noise_alone_is_not_read_as_change():
    rejected = sum(3 - len(valid([t for a in ACTIONS for t in sample(a, 1.0, 10, 100, noise=1.8, seed=s)]))
                   for s in range(40))
    assert rejected <= 6  # of 120, at level 0.01


def run(governor, effects, start, n, seed=0):
    rng = random.Random(f"{start}/{seed}")
    updates = []
    for t in range(start, start + n):
        s, a = rng.uniform(-3, 3), rng.choice(ACTIONS)
        updates.append(governor.observe(Transition(s, a, s + effects[a] + rng.gauss(0, 0.3), t)))
    return updates


BEFORE = {"a": 2.0, "b": 0.0, "c": -1.0}
AFTER = {**BEFORE, "a": -2.0}


def governor(value=None, **config):
    return AdaptiveModelGovernor([ModelSpec.of(LINEAR)], GovernorConfig(**{"local_alpha": 0.01, **config}), value=value)


def test_a_local_switch_keeps_what_did_not_change():
    g = governor()
    run(g, BEFORE, 0, 300)
    updates = run(g, AFTER, 300, 100)
    assert any(u.action == "switch" for u in updates)
    counts = g.registry.serving.model.samples_per_action
    assert counts["b"] > 100 and counts["c"] > 100 and counts["a"] < 60
    assert abs(g.predict(0.0, "a").mean + 2.0) < 0.3


def test_a_recalled_model_does_not_absorb_data_it_had_only_set_aside():
    g = governor()
    for i, effects in enumerate((BEFORE, AFTER, BEFORE, AFTER)):
        run(g, effects, i * 300, 300)
        assert abs(g.predict(0.0, "a").mean - effects["a"]) < 0.3
    assert any(d.action is RevisionAction.ROLLBACK for d in g.decisions)


def test_overturning_refits_are_reported_with_and_without_local_revision():
    for alpha in (None, 0.01):
        g = governor(local_alpha=alpha)
        run(g, BEFORE, 0, 300)
        run(g, {a: -v - 1 for a, v in BEFORE.items()}, 300, 300)
        assert all(d.action is RevisionAction.UPDATE for d in g.decisions if d.overturned)
        assert not g._on_older  # everything has been relearned by now


def loss(x):
    return -x * x


def test_value_weighs_gain_harm_and_time_left():
    # The incumbent thinks "a" is best; the challenger thinks "b" is.
    forecasts = [({"a": 0.0, "b": 2.0}, {"a": 2.0, "b": 0.0})]
    value = RevisionValue(100.0, loss, 1000)
    assert value.net(0, 10.0, 1, forecasts) > 0
    assert value.net(980, 10.0, 1, forecasts) < 0       # too late to repay
    assert value.net(0, -10.0, 1, forecasts) < 0        # probably wrong
    assert value.net(0, 10.0, 1, [({"a": 0.0, "b": 2.0}, {"a": 0.5, "b": 2.0})]) == -100.0  # changes no action
    assert value.net(0, 10.0, 1, []) == -100.0
    with pytest.raises(ValueError):
        RevisionValue(-1.0, loss, 10)


def test_a_prohibitive_price_keeps_the_incumbent():
    g = governor(value=RevisionValue(1e9, loss, 1000))
    run(g, BEFORE, 0, 300)
    assert not any(u.changed for u in run(g, AFTER, 300, 300))
