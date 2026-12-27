import random

import pytest

from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, AnswerSource, RecheckInvestigator, SelfModel, SelfModelInvestigator,
)
from transintelligence.prediction import Prediction, Transition

ACTIONS = ("a", "b", "c")


class Reporter:
    """Predicts fixed means and says where its answers come from."""

    def __init__(self, sources, means, epistemic=0.05):
        self.revised, self.sources, self.means, self.epistemic = True, sources, means, epistemic

    def known_actions(self): return set(self.means)
    def answer_sources(self): return self.sources
    def predict(self, state, action): return Prediction(action, self.means[action], 0.3, self.epistemic)


def seen(action, value, n):
    return tuple(Transition(0.0, action, value, i) for i in range(n))


MEANS = {"a": 0.5, "b": 1.5, "c": 1.5}


def reporter(b=(), from_before=True, **kwargs):
    return Reporter({"a": AnswerSource(False, seen("a", 0.5, 9)), "b": AnswerSource(from_before, b),
                     "c": AnswerSource(False, seen("c", 1.5, 9))}, MEANS, **kwargs)


def test_unchecked_old_answers_are_doubted_and_new_ones_are_not():
    own = SelfModel(2.0).assess(reporter())
    assert own["b"].doubt > 0.5 and own["b"].likely_error == 4.0
    assert own["a"].doubt == own["c"].doubt == 0.0


def test_checks_confirm_or_undermine_an_answer():
    model = SelfModel(2.0)
    confirmed, refuted = (model.assess(reporter(seen("b", v, 4)))["b"] for v in (1.5, -1.0))
    assert confirmed.doubt < 0.3 and confirmed.likely_error < 0.05    # could now only be slightly wrong
    assert refuted.doubt > 0.99 and refuted.likely_error > 4.0


def test_nothing_is_doubted_before_the_first_revision():
    models = reporter()
    models.revised = False
    assert all(s.doubt == 0.0 for s in SelfModel(2.0).assess(models).values())
    assert SelfModelInvestigator(SelfModel(2.0), lambda x: -x * x, 1000).propose(0.0, models, ACTIONS, 0) is None
    assert RecheckInvestigator(3).propose(0.0, models, ACTIONS, 0) is None


def propose(models, time=0, total=1000):
    return SelfModelInvestigator(SelfModel(2.0), lambda x: -x * x, total).propose(0.0, models, ACTIONS, time)


def test_it_retries_the_answer_it_has_reason_to_doubt():
    assert propose(reporter()).action == "b"


def test_it_stops_once_checked_or_when_too_little_time_is_left():
    assert propose(reporter(seen("b", 1.5, 8), epistemic=0.01)) is None
    assert propose(reporter(), time=999) is None


def test_the_fixed_schedule_checks_every_action_equally():
    assert RecheckInvestigator(3).propose(0.0, reporter(), ACTIONS, 0).action == "b"
    assert RecheckInvestigator(3).propose(0.0, reporter(seen("b", 0, 3)), ACTIONS, 0) is None


def test_a_governor_reports_where_its_answers_come_from():
    rng, g, effects = random.Random(0), AdaptiveModelGovernor(), {"a": 2.0, "b": 0.0, "c": -1.0}
    for t in range(600):
        if t == 300:
            effects["a"] = -2.0
            assert not g.revised and not any(s.since for s in g.answer_sources().values())
        s, a = rng.uniform(-3, 3), rng.choice(ACTIONS)
        g.observe(Transition(s, a, s + effects[a] + rng.gauss(0, 0.3), t))
        if g.answer_sources():
            assert sum(x.unlearned for x in g.answer_sources().values()) == g._since_refit
    sources = g.answer_sources()
    assert g.revised and not sources["a"].from_before and sources["b"].from_before and sources["c"].from_before
    assert all(t.action == "a" for t in sources["a"].since) and len(sources["a"].since) > 50


def test_a_change_must_have_a_size():
    with pytest.raises(ValueError):
        SelfModel(0.0)
