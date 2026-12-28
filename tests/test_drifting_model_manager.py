import math
import random

import pytest

from transintelligence.meta_intelligence import (
    DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers,
)
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm, ProbabilisticDynamicsModel


def feed(models, n, effect, seed=0, start=0, actions=("a", "b"), noise=0.3):
    rng = random.Random(seed)
    for t in range(start, start + n):
        x, action = rng.uniform(-3, 3), actions[t % len(actions)]
        models.observe(Transition(x, action, x + effect(action, t) + rng.gauss(0, noise), t))


def test_without_drift_it_agrees_with_least_squares():
    models, data, rng = DriftingModelManager(config=DriftConfig(rates=(0.0,), least_doubt=0.0)), [], random.Random(1)
    for t in range(200):
        x = rng.uniform(-3, 3)
        data.append(Transition(x, "a", 0.5 * x + 1 + rng.gauss(0, 0.3), t))
        models.observe(data[-1])
    p, q = models.predict(1.5, "a"), ProbabilisticDynamicsModel.fit(data).predict_distribution(1.5, "a")
    assert p.mean == pytest.approx(q.mean, abs=2e-3)
    assert p.aleatoric_sigma == pytest.approx(q.aleatoric_sigma, rel=0.15)
    assert p.epistemic_sigma == pytest.approx(q.epistemic_sigma, rel=0.15)


def test_a_still_world_is_believed_to_be_still_and_a_moving_one_is_not():
    still, moving = DriftingModelManager(), DriftingModelManager()
    feed(still, 2000, lambda a, t: 1.0)
    rng, level = random.Random(3), {"a": [0.0], "b": [0.0]}
    for _ in range(2000):
        for a in level:
            level[a].append(level[a][-1] + rng.gauss(0, 0.05))
    feed(moving, 2000, lambda a, t: level[a][t])
    assert still.shared_rate() <= 1e-4
    assert moving.shared_rate() >= 1e-2  # truly 0.05^2 / 0.3^2 = 0.028


def test_it_recovers_within_a_few_outcomes_of_a_sudden_change():
    models = DriftingModelManager()
    feed(models, 1000, lambda a, t: 1.0)
    feed(models, 16, lambda a, t: -2.0, seed=9, start=1000, actions=("a",))
    assert models.predict(0.0, "a").mean == pytest.approx(-2.0, abs=0.4)
    assert models.predict(0.0, "b").mean == pytest.approx(1.0, abs=0.2)


def test_an_answer_grows_less_certain_until_it_is_checked():
    models = DriftingModelManager(config=DriftConfig(rates=(1e-2,)))
    feed(models, 100, lambda a, t: 1.0)
    fresh = models.predict(0.0, "b").epistemic_sigma
    feed(models, 300, lambda a, t: 1.0, start=100, actions=("a",))
    stale = models.predict(0.0, "b").epistemic_sigma
    models.observe(Transition(0.0, "b", 1.0, 400))
    assert stale > 2 * fresh
    assert models.predict(0.0, "b").epistemic_sigma < stale


def test_a_single_wild_outcome_does_not_overturn_the_model():
    models = DriftingModelManager()
    feed(models, 600, lambda a, t: 1.0)
    models.observe(Transition(0.0, "a", 6.0, 600))
    feed(models, 10, lambda a, t: 1.0, seed=5, start=601, actions=("a",))
    assert models.predict(0.0, "a").mean == pytest.approx(1.0, abs=0.4)


def test_late_outcomes_are_accepted():
    models = DriftingModelManager()
    feed(models, 100, lambda a, t: 1.0)
    models.observe(Transition(0.0, "a", 1.0, 40))
    p = models.predict(0.0, "a")
    assert math.isfinite(p.mean) and p.epistemic_sigma > 0


def test_a_late_outcome_from_before_a_change_barely_counts():
    def answer(late):
        models = DriftingModelManager()
        feed(models, 600, lambda a, t: 1.0, actions=("a",))
        feed(models, 30, lambda a, t: -2.0, seed=9, start=600, actions=("a",))
        before = models.predict(0.0, "a"), models.rate("a"), models.shared_rate()
        for t in late:
            models.observe(Transition(0.0, "a", 1.0, t))
        return before, (models.predict(0.0, "a"), models.rate("a"), models.shared_rate())
    before, after = answer(range(560, 570))
    assert after[1:] == before[1:]                                  # it says nothing about how to predict now
    assert after[0].mean == pytest.approx(before[0].mean, abs=0.3)  # ten fresh ones would move it by far more
    assert before[0].mean == pytest.approx(-2.0, abs=0.3)


def test_late_outcomes_leave_it_where_it_would_be_had_they_come_in_order():
    rng = random.Random(6)
    data = [Transition(rng.uniform(-3, 3), rng.choice("ab"), rng.gauss(0, 1), t) for t in range(200)]
    late = data[:120] + data[125:] + data[120:125][::-1]
    results = []
    for order in (data, late):
        models = DriftingModelManager(config=DriftConfig(rates=(1e-2,)))
        for t in order:
            models.observe(t)
        results.append([models.predict(1.0, a).mean for a in "ab"])
    assert results[0] == pytest.approx(results[1], abs=1e-9)


def test_an_outcome_too_late_to_place_is_ignored():
    models = DriftingModelManager(config=DriftConfig(late_limit=10))
    feed(models, 100, lambda a, t: 1.0, actions=("a",))
    before = models.predict(0.0, "a")
    models.observe(Transition(0.0, "a", 50.0, 3))
    assert models.predict(0.0, "a") == before
    models.observe(Transition(0.0, "a", 1.0, 95))
    assert models.predict(0.0, "a") != before


def test_it_works_with_the_curved_form():
    models, rng = DriftingModelManager(FunctionalForm.SIGNED_QUADRATIC), random.Random(2)
    for t in range(400):
        x = rng.uniform(-3, 3)
        models.observe(Transition(x, "a", x - 0.2 * x * abs(x) + rng.gauss(0, 0.1), t))
    assert models.predict(2.0, "a").mean == pytest.approx(1.2, abs=0.15)


def test_it_probes_an_action_that_may_have_improved_but_not_in_a_still_world():
    def probes(rate):
        models = DriftingModelManager(config=DriftConfig(rates=(rate,), least_doubt=0.0))
        investigator = SelfModelInvestigator(ShortLivedAnswers(20), lambda y: y, 10_000)
        feed(models, 60, lambda a, t: 1.0 if a == "a" else 0.6)
        rng, count = random.Random(4), 0
        for t in range(60, 660):
            x = rng.uniform(-3, 3)
            if investigator.propose(x, models, ("a", "b"), t) is not None:
                count += 1
            models.observe(Transition(x, "a", x + 1 + rng.gauss(0, 0.3), t))
        return count
    assert probes(1e-2) > probes(0.0)


@pytest.mark.parametrize("bad", ((), (-0.1,)))
def test_bad_rates_are_refused(bad):
    with pytest.raises(ValueError):
        DriftingModelManager(config=DriftConfig(rates=bad))


def test_least_doubt_reaches_only_unchecked_answers_and_only_their_uncertainty():
    plain, doubting = DriftingModelManager(config=DriftConfig(least_doubt=0.0)), DriftingModelManager(config=DriftConfig(least_doubt=1e-2))
    for models in (plain, doubting):
        feed(models, 400, lambda a, t: 1.0)
        feed(models, 400, lambda a, t: 1.0, start=400, actions=("a",))
    for action in "ab":
        assert plain.predict(0.0, action).mean == doubting.predict(0.0, action).mean
    assert plain.shared_rate() <= 1e-4  # what was seen held still
    assert doubting.predict(0.0, "b").epistemic_sigma > 3 * plain.predict(0.0, "b").epistemic_sigma
    assert doubting.predict(0.0, "a").epistemic_sigma < 0.2 * doubting.predict(0.0, "b").epistemic_sigma


def test_least_doubt_adds_nothing_when_the_believed_rate_is_higher():
    answers = []
    for least in (0.0, 1e-3):
        models = DriftingModelManager(config=DriftConfig(rates=(1e-2,), least_doubt=least))
        feed(models, 200, lambda a, t: 1.0)
        answers.append(models.predict(0.0, "b"))
    assert answers[0] == answers[1]


def test_a_capped_error_teaches_less_but_a_real_change_is_still_learned():
    plain, capped = DriftingModelManager(), DriftingModelManager(config=DriftConfig(outlier_limit=3.0))
    for models in (plain, capped):
        feed(models, 400, lambda a, t: 1.0)
        models.observe(Transition(0.0, "a", 100.0, 400))
    assert abs(capped.predict(0.0, "a").mean - 1.0) < 0.2 * abs(plain.predict(0.0, "a").mean - 1.0)
    assert capped.predict(0.0, "a").aleatoric_sigma < 0.5 * plain.predict(0.0, "a").aleatoric_sigma
    feed(capped, 100, lambda a, t: 6.0, start=401)
    assert capped.predict(0.0, "a").mean == pytest.approx(6.0, abs=0.7)


def test_late_outcomes_are_capped_too():
    models = DriftingModelManager(config=DriftConfig(outlier_limit=3.0))
    feed(models, 400, lambda a, t: 1.0)
    before = models.predict(0.0, "a").mean
    models.observe(Transition(0.0, "a", 1000.0, 390))
    assert models.predict(0.0, "a").mean == pytest.approx(before, abs=0.5)


@pytest.mark.parametrize("bad", (0.0, -1.0))
def test_a_useless_outlier_limit_is_refused(bad):
    with pytest.raises(ValueError):
        DriftingModelManager(config=DriftConfig(outlier_limit=bad))
