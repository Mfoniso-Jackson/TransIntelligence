import random

import pytest

from transintelligence.meta_intelligence import DriftConfig, DriftingModelManager
from transintelligence.prediction import Transition
from transintelligence.world_models import ContextForm, FunctionalForm


def test_it_checks_its_input():
    assert ContextForm(2).features((3.0, 4.0)) == (1.0, 3.0, 4.0)
    assert ContextForm(2).n_parameters == 3
    with pytest.raises(ValueError):
        ContextForm(2).features((1.0,))
    with pytest.raises(ValueError):
        ContextForm(0)


@pytest.mark.parametrize("limit", (None, 3.0))
def test_with_one_number_it_agrees_with_the_linear_form(limit):
    config = DriftConfig(outlier_limit=limit)
    one, many = DriftingModelManager(FunctionalForm.LINEAR, config), DriftingModelManager(ContextForm(1), config)
    one._enough = 0  # the only intended difference
    rng = random.Random(1)
    for t in range(300):
        x, a = rng.gauss(0, 2), rng.choice("ab")
        y = (t > 150) * 2 + x * (a == "a") + rng.gauss(0, 0.3)
        one.observe(Transition(x, a, y, t))
        many.observe(Transition((x,), a, y, t))
    for a in "ab":
        p, q = one.predict(1.5, a), many.predict((1.5,), a)
        assert q.mean == pytest.approx(p.mean, rel=1e-6)
        assert q.epistemic_sigma == pytest.approx(p.epistemic_sigma, rel=1e-6)
        assert q.aleatoric_sigma == pytest.approx(p.aleatoric_sigma, rel=1e-6)


def test_it_learns_several_effects_and_follows_a_change_in_one():
    models, rng, truth = DriftingModelManager(ContextForm(4)), random.Random(2), [0.5, -1.0, 0.0, 2.0]
    for t in range(1600):
        if t == 800:
            truth[1] = 1.0
        x = tuple(rng.gauss(0, 1) for _ in range(4))
        models.observe(Transition(x, "a", 1.0 + sum(b * v for b, v in zip(truth, x)) + rng.gauss(0, 0.2), t))
    assert models.predict((0.0, 1.0, 0.0, 0.0), "a").mean == pytest.approx(2.0, abs=0.2)
    assert models.predict((0.0, 0.0, 0.0, 1.0), "a").mean == pytest.approx(3.0, abs=0.2)


def test_late_outcomes_are_put_in_their_place():
    rng = random.Random(3)
    data = [Transition((rng.gauss(0, 1), rng.gauss(0, 1)), "a", rng.gauss(0, 1), t) for t in range(40)]
    config = DriftConfig(outlier_limit=None)
    ordered, late = DriftingModelManager(ContextForm(2), config), DriftingModelManager(ContextForm(2), config)
    for t in data:
        ordered.observe(t)
    for t in data[:30] + data[31:] + [data[30]]:
        late.observe(t)
    for i in range(len(config.rates)):
        assert late._actions["a"].filters[i].mean == pytest.approx(ordered._actions["a"].filters[i].mean)
