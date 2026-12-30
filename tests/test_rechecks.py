import random

import pytest

from transintelligence.agents.interfaces import Probe
from transintelligence.meta_intelligence import (
    BoundedRechecks, DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers,
)
from transintelligence.prediction import Transition


class Never:
    """An investigator that never asks."""

    def propose(self, state, models, actions, time):
        return None

    def observe(self, prediction, transition):
        pass

    def revised(self, models, actions, time):
        pass


def live(investigator, level, n=6000, noise=0.01, seed=0):
    """Plays; `level(action, t)` is the true mean. Returns the actions taken."""
    models, rng, taken = DriftingModelManager(config=DriftConfig(outlier_limit=3.0)), random.Random(seed), []
    for t in range(n):
        if t < 40:
            action = "ab"[t % 2]
        else:
            probe = investigator.propose(0.0, models, "ab", t)
            action = probe.action if probe else max("ab", key=lambda a: models.predict(0.0, a).mean)
        taken.append(action)
        models.observe(Transition(0.0, action, level(action, t) + rng.gauss(0, noise), t))
    return taken


def bad_spell(action, t):
    """a is best by 0.5, but looks 2 worse for a while from step 40."""
    return 0.5 - 2.5 * (40 <= t < 90) if action == "a" else 0.0


def utility(y):
    return y


def test_an_action_left_in_a_bad_spell_is_found_again():
    usual = SelfModelInvestigator(ShortLivedAnswers(60), utility, 6000)
    assert live(usual, bad_spell)[-3000:].count("a") == 0  # the defect of experiment 42
    floored = BoundedRechecks(SelfModelInvestigator(ShortLivedAnswers(60), utility, 6000), utility, 1e-3)
    assert live(floored, bad_spell)[-3000:].count("a") > 2990


@pytest.mark.parametrize("gap", (0.1, 1.0))
def test_retries_of_a_worse_action_cost_about_the_budget(gap):
    taken = live(BoundedRechecks(Never(), utility, 1e-3), lambda a, t: 0.0 if a == "a" else -gap, n=8000)
    spent = gap * taken[40:].count("b") / 7960
    assert 0.0005 < spent < 0.0013


def test_no_follow_up_unless_the_retry_did_better():
    taken = live(BoundedRechecks(Never(), utility, 1e-3), lambda a, t: 0.0 if a == "a" else -1.0)
    tries = [t for t, a in enumerate(taken) if a == "b" and t >= 40]
    assert tries and all(b - a > 100 for a, b in zip(tries, tries[1:]))


def test_the_inner_investigator_is_asked_first():
    class Always(Never):
        def propose(self, state, models, actions, time):
            return Probe("b", "always")
    models = DriftingModelManager()
    for t in range(10):
        models.observe(Transition(0.0, "ab"[t % 2], 1.0, t))
    assert BoundedRechecks(Always(), utility, 1.0).propose(0.0, models, "ab", 10).reason == "always"


def test_nothing_is_asked_before_anything_is_known():
    assert BoundedRechecks(Never(), utility, 1.0).propose(0.0, DriftingModelManager(), "ab", 0) is None


def test_losing_first_place_without_a_surprise_changes_nothing():
    def level(action, t):  # a gets worse little by little; b is steady
        return 0.5 - t * 2e-4 if action == "a" else 0.0
    plain, looking = (live(BoundedRechecks(Never(), utility, 1e-4, first_look=k, surprise=6.0), level, noise=0.1) for k in (None, 10))
    assert plain == looking and plain[-1000:].count("a") < 20


def test_a_former_best_is_looked_at_soon_and_then_ever_less_often():
    investigator = BoundedRechecks(Never(), utility, 1e-6, first_look=10)
    taken = live(investigator, lambda a, t: 0.5 - 2.5 * (t >= 60) if a == "a" else 0.0)  # it never recovers
    tries = [t for t, a in enumerate(taken) if a == "a" and t > 100]
    waits = [b - a for a, b in zip(tries, tries[1:])]
    assert 4 <= len(tries) <= 12 and all(b >= 1.9 * a for a, b in zip(waits, waits[1:]))
    back = live(BoundedRechecks(Never(), utility, 1e-6, first_look=10), bad_spell)
    assert back[300:].count("a") > 5600


def test_with_a_curved_utility_a_surprise_is_still_judged_in_standard_deviations():
    def closeness(y):
        return -y * y
    models, rng = DriftingModelManager(), random.Random(0)
    investigator = BoundedRechecks(Never(), closeness, 1e-6, first_look=10)
    for t in range(600):
        if t >= 40:
            investigator.propose(0.0, models, "ab", t)
        action = "ab"[t % 2] if t < 40 else "a"
        models.observe(Transition(0.0, action, (0.0 if action == "a" else 5.0) + rng.gauss(0, 0.1), t))
    assert not investigator._wait
    models.observe(Transition(0.0, "a", 0.5, 600))
    investigator.propose(0.0, models, "ab", 601)
    assert "a" in investigator._wait


@pytest.mark.parametrize("budget, follow_ups", ((0.0, 5), (-1.0, 5), (1.0, -1)))
def test_useless_settings_are_refused(budget, follow_ups):
    with pytest.raises(ValueError):
        BoundedRechecks(Never(), utility, budget, follow_ups)


def test_the_manager_reports_its_newest_outcome():
    models = DriftingModelManager()
    assert models.last_outcome("a") is None
    for t, y in ((0, 1.0), (5, 2.0), (3, 9.0)):  # the last one arrives late
        models.observe(Transition(0.0, "a", y, t))
    assert models.last_outcome("a") == (5, 2.0)
