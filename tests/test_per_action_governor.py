import random

import pytest

from environments.transworld import LongLivedEnv
from experiments.exp29_long_lived_self_model.run import PATTERNS, simulate
from experiments.exp30_per_action_governor.run import per_action
from transintelligence.meta_intelligence import AdaptiveModelGovernor, PerActionConfig, PerActionGovernor, SelfModel
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

ACTIONS = ("a", "b", "c")
BEFORE = {"a": 2.0, "b": 0.0, "c": -1.0}
AFTER = {**BEFORE, "a": -1.0}


def run(governor, effects, start, n, noise=0.3, slope=lambda a: 1.0, only=None):
    rng = random.Random(start)
    updates = []
    for t in range(start, start + n):
        s, a = rng.uniform(-3, 3), only or rng.choice(ACTIONS)
        updates.append(governor.observe(Transition(s, a, slope(a) * s + effects[a] + rng.gauss(0, noise), t)))
    return updates


def trained(**config):
    governor = PerActionGovernor(config=PerActionConfig(**config))
    run(governor, BEFORE, 0, 300)
    return governor


def test_nothing_is_revised_while_nothing_changes():
    governor = trained()
    run(governor, BEFORE, 300, 2000)
    assert not governor.revised and governor.known_actions() == set(ACTIONS)


def test_only_the_changed_action_is_revised_and_within_a_few_outcomes():
    governor = trained()
    run(governor, AFTER, 300, 6, only="a")
    assert [r.action for r in governor.revisions] == ["a"] and governor.revisions[0].kind == "moved"
    assert abs(governor.predict(0.0, "a").mean + 1.0) < 0.4 and abs(governor.predict(2.0, "a").mean - 1.0) < 0.4
    assert abs(governor.predict(0.0, "b").mean) < 0.2


def test_the_replaced_model_is_kept_in_the_audit_trail():
    governor = trained()
    run(governor, AFTER, 300, 6, only="a")
    assert abs(governor.revisions[0].replaced.predict(0.0, "a") - 2.0) < 0.2 and governor.revisions[0].onset >= 300


def test_two_actions_can_change_at_once():
    governor = trained()
    run(governor, {"a": -1.0, "b": 2.0, "c": -1.0}, 300, 40)
    assert {r.action for r in governor.revisions} == {"a", "b"}


def test_a_change_that_is_not_a_constant_move_is_learned_too():
    governor = trained()
    run(governor, BEFORE, 300, 200, slope=lambda a: -0.5 if a == "a" else 1.0)
    assert abs(governor.predict(2.0, "a").mean - 1.0) < 0.4 and abs(governor.predict(-2.0, "a").mean - 3.0) < 0.4


def test_an_outlier_is_not_a_change():
    governor = trained()
    governor.observe(Transition(0.0, "a", 9.0, 300))
    run(governor, BEFORE, 301, 100)
    assert not governor.revised and abs(governor.predict(0.0, "a").mean - 2.0) < 0.2


def test_without_keeping_shifted_data_one_change_is_revised_once():
    governor = trained(keep_shifted=False)
    run(governor, AFTER, 300, 60, only="a")
    assert len(governor.revisions) == 1 and abs(governor.predict(0.0, "a").mean + 1.0) < 0.3


@pytest.mark.parametrize("make", [trained, lambda: _trained_whole()])
def test_late_news_from_before_a_change_is_not_held_against_the_new_model(make):
    governor = make()
    run(governor, AFTER, 400, 200)
    assert governor.revised
    after = governor.predict(0.0, "a").mean
    count = len(governor.revisions) if isinstance(governor, PerActionGovernor) else len(governor._residuals)
    for t in range(300, 340):
        governor.observe(Transition(0.0, "a", 2.0, t))
    if isinstance(governor, PerActionGovernor):
        assert len(governor.revisions) == count
    else:
        assert all(r.time >= 400 or r.time < 300 for r in governor._residuals)
    assert abs(governor.predict(0.0, "a").mean - after) < 0.3


def _trained_whole():
    governor = AdaptiveModelGovernor()
    run(governor, BEFORE, 0, 300)
    return governor


def test_tilted_worlds_change_slopes_and_not_effects():
    env = LongLivedEnv(PATTERNS["same_two"], 2000, 0, tilts=True)
    assert len(set(map(str, env.effects))) == 1 and len(set(map(str, env.slopes))) == len(env.slopes) > 5
    assert all(s["tiny_up"] == 1.0 for s in env.slopes)


def test_it_beats_the_present_governor_when_changes_are_frequent():
    ours = simulate("per_action", "any_one", "linear", 1000, 3000, make=per_action())
    theirs = simulate("governor", "any_one", "linear", 1000, 3000)
    assert ours["regret"] < 0.6 * theirs["regret"]


def test_a_refitted_model_gets_a_new_id():
    governor = PerActionGovernor()
    seen = {}
    for start in range(0, 200):
        run(governor, BEFORE, start, 1, only="a")
        p = governor.predict(1.0, "a")
        if p is not None:
            assert seen.setdefault(p.model_id, p.mean) == p.mean


def test_the_self_model_does_not_mix_errors_from_different_fits():
    governor, cached = trained(), SelfModel(2.0)
    for start in range(300, 420):  # assessed after every outcome, so that sums are carried forward
        run(governor, AFTER, start, 1)
        now = cached.assess(governor)
        assert now == SelfModel(2.0).assess(governor)
    assert governor.revised


def test_an_action_without_a_model_yet_has_no_answer_to_report():
    governor = PerActionGovernor()
    run(governor, BEFORE, 0, 100, only="a")
    governor.observe(Transition(0.0, "b", 0.0, 100))
    run(governor, AFTER, 101, 10, only="a")
    assert governor.revised and set(governor.answer_sources()) == {"a"} == set(SelfModel(2.0).assess(governor))
