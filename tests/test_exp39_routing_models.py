import pytest

np = pytest.importorskip("numpy")

from experiments.exp39_routing_models.prepare import OnlyTables, projection, words  # noqa: E402
from experiments.exp39_routing_models.routing import WARMUP, LinUCB, blocks, drifting, linucb, make_stream, play, references  # noqa: E402


def data(n=1500, seed=0):
    """Model 0 is best where the first number is positive, model 1 elsewhere."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    chance = np.stack([0.5 + 0.4 * np.sign(x[:, 0]), 0.5 - 0.4 * np.sign(x[:, 0]), np.full(n, 0.3)], 1)
    return x, (rng.random((n, 3)) < chance).astype(float), np.ones((n, 3))


def test_both_learners_use_the_context():
    d = data()
    stream = make_stream(d, np.arange(1500), 0.0, "steady", 2)
    known = references(stream)
    for make in (drifting(20, least_doubt=3e-4, prior_variance=1.0, own_memory=0.0), linucb(1.0, 0.1, 30.0)):
        assert play(make, stream, 0) > known["best_single"] + 0.15
    blind = make_stream(d, np.arange(1500), 0.0, "steady", 0)
    assert play(linucb(1.0, 0.1, 30.0), blind, 0) < known["best_single"] + 0.05


def test_changes_happen_when_and_where_they_should():
    d = data(900)
    rows = np.arange(900)
    steady, decline, dearer = (make_stream(d, rows, 0.1, k, 2).worth for k in ("steady", "decline", "dearer"))
    best = int(steady.mean(0).argmax())
    others = [m for m in range(3) if m != best]
    assert (decline[:, others] == steady[:, others]).all() and (dearer[:, others] == steady[:, others]).all()
    assert (decline[:300] == steady[:300]).all() and (decline[600:] == steady[600:]).all()
    assert decline[300:600, best].mean() < steady[300:600, best].mean()
    assert np.allclose(steady[300:, best] - dearer[300:, best], 0.4)
    assert (d[1] == data(900)[1]).all()  # the data itself is left alone


def test_streams_share_no_question():
    parts = blocks(1000, 300, 1)
    assert len(parts) == 3 and len(set(np.concatenate(parts).tolist())) == 900


def test_a_player_learns_only_from_the_model_it_chose():
    seen = []

    class Spy(LinUCB):
        def observe(self, x, model, y, step):
            seen.append((model, y, step))
            super().observe(x, model, y, step)

    stream = make_stream(data(200), np.arange(200), 0.0, "steady", 2)
    play(lambda k, size, n: Spy(k, size, 1.0, 0.1, 10.0), stream, 0)
    assert [s for *_, s in seen] == list(range(200)) and len(seen) == 200
    centre = np.mean([stream.worth[s, m] for m, _, s in seen[:WARMUP]])
    assert all(y == pytest.approx(stream.worth[s, m] - centre) for m, y, s in seen)


def test_projection_keeps_what_tells_models_apart():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 40))
    outcome = np.outer(x[:, 3], np.arange(1, 21)) + rng.normal(size=(500, 20))
    assert abs(np.corrcoef((x @ projection(x, outcome))[:, 0], x[:, 3])[0, 1]) > 0.98


def test_words_ignore_case_and_order():
    a, b = words(["Solve x + 2", "2 + X solve"])
    assert np.allclose(a, b)


def test_a_pickle_with_code_in_it_is_refused(tmp_path):
    import os
    import pickle

    class Bad:
        def __reduce__(self):
            return os.getcwd, ()

    (tmp_path / "bad.pkl").write_bytes(pickle.dumps(Bad()))
    with open(tmp_path / "bad.pkl", "rb") as f, pytest.raises(pickle.UnpicklingError):
        OnlyTables(f).load()
