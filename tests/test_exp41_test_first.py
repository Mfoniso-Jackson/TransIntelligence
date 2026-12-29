import pytest

np = pytest.importorskip("numpy")

from experiments.exp41_test_first.players import (LENGTH, SAMPLE, Commit, World, fixed, learns, make_world, manager, play, references, retest)  # noqa: E402

MANAGER = manager(5, least_doubt=1e-3, prior_variance=0.1, own_memory=0.0)
LEARNS = learns(0.1, 30.0, 0.95)


def world(n=900, seed=0, flip=False):
    """Model 0 is better where the first number is positive, model 1 elsewhere; model 2 is poor."""
    rng = np.random.default_rng(seed)

    def some(n):
        x = rng.normal(size=(n, 2))
        good = x[:, 0] > 0
        chance = np.stack([np.where(good, 0.9, 0.2), np.where(good, 0.1, 0.8), np.full(n, 0.2)], 1)
        return x, (rng.random((n, 3)) < chance).astype(float)

    sx, sw = some(300)
    x, w = some(n)
    if flip:
        w[n // 3:, :] = w[n // 3:, ::-1]
    return World(sx, sw, np.full(300, 0.3), x, w, np.full((n, 3), 0.1))


def test_the_bill_for_the_sample_is_paid():
    w = world()
    picked = int(w.sample_worth[:50].mean(0).argmax())
    assert play(Commit, 50, w, 0) == pytest.approx(w.worth[:, picked].mean() - 50 * 0.3 / 900)


def test_retesting_pays_for_the_other_models_and_notices_a_change():
    w = world(flip=True)
    seen = []

    class Watch(type(retest(300, 20, 0.0)(3, 2, 900))):
        def choose(self, x, step):
            seen.append(self.model)
            return self.model

    value = play(lambda k, size, n: Watch(k, size, n, 300, 20, 0.0), 50, w, 0)
    expected = w.worth[np.arange(900), seen].sum() - 50 * 0.3 - 40 * 0.2
    assert value == pytest.approx(expected / 900)
    assert seen[0] != 2 and seen[330] != 0


@pytest.mark.parametrize("make", [fixed(30.0), LEARNS, MANAGER])
def test_those_who_read_the_question_beat_the_best_single_model(make):
    w = world()
    assert play(make, 50, w, 0) + 50 * 0.3 / 900 > references(w)["best_single"] + 0.1


@pytest.mark.parametrize("make", [LEARNS, MANAGER])
def test_a_sample_helps_learners_at_the_start(make):
    w = world(150)
    free = World(w.sample_x, w.sample_worth, np.zeros(300), w.x, w.worth, w.bill)
    assert play(make, 100, free, 0) > play(make, 0, free, 0) + 0.05


def test_world_keeps_the_sample_apart_and_changes_only_the_stream():
    rng = np.random.default_rng(1)
    n = SAMPLE + LENGTH
    data = rng.normal(size=(n, 4)), rng.random((n, 5)) * np.linspace(0.5, 1.0, 5), rng.random((n, 5))
    before = [a.copy() for a in data]
    rows, topics = rng.permutation(n), ["a", "b"] * (n // 2)
    some = np.array([4, 0, 2])
    steady, decline, dearer = (make_world(data, topics, rows, 0.1, k, 2, 0, some) for k in ("steady", "decline", "dearer"))
    best = int(steady.worth.mean(0).argmax())
    assert steady.worth.shape == (LENGTH, 3) and np.allclose(steady.sample_worth, data[1][rows[:SAMPLE]][:, some] - 0.1 * data[2][rows[:SAMPLE]][:, some])
    assert (decline.sample_worth == steady.sample_worth).all() and (dearer.sample_worth == steady.sample_worth).all()
    third = LENGTH // 3
    assert (decline.worth[:third] == steady.worth[:third]).all() and decline.worth[third:2 * third, best].mean() < steady.worth[third:2 * third, best].mean()
    assert np.allclose(dearer.bill[third:, best], 5 * steady.bill[third:, best]) and np.allclose(steady.sample_bill, 0.1 * data[2][rows[:SAMPLE]][:, some].sum(1))
    assert all((a == b).all() for a, b in zip(data, before))


def test_the_learning_retest_uses_answers_between_tests():
    from experiments.exp41_test_first.followup import RetestLearning
    p = RetestLearning(2, 2, 100, 50, 5, 1.0, 1.0, True)
    p.start(np.zeros((4, 2)), np.array([[1.0, 0.8]] * 4))
    assert p.model == 0
    for t in range(4):
        p.observe(np.zeros(2), 0, 0.0, t)
    assert p.model == 1 and p.total == pytest.approx([4.0, 3.2]) and p.weight == pytest.approx([8.0, 4.0])


def test_the_suggested_retest_only_switches_after_a_round():
    from experiments.exp41_test_first.followup import RetestLearning
    p = RetestLearning(2, 2, 100, 50, 2, 0.5, 1.0, False)
    p.start(np.zeros((4, 2)), np.array([[1.0, 0.8]] * 4))
    for t in range(50):
        p.observe(np.zeros(2), 0, 0.0, t)
    assert p.model == 0
    p.observe_all(np.array([0.0, 0.8]), 50)
    assert p.model == 0
    p.observe_all(np.array([0.0, 0.8]), 51)
    assert p.model == 1
