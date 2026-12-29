import pytest

np = pytest.importorskip("numpy")

from experiments.exp39_routing_models.routing import WARMUP, play, references  # noqa: E402
from experiments.exp40_tougher_rivals.rivals import LearnsItsForgetting, Pareto, by_topic, learns_its_forgetting, pareto, stream_of  # noqa: E402


def data(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    chance = np.stack([0.5 + 0.4 * np.sign(x[:, 0]), 0.5 - 0.4 * np.sign(x[:, 0]), np.full(n, 0.3)], 1)
    return x, (rng.random((n, 3)) < chance).astype(float), np.ones((n, 3))


@pytest.mark.parametrize("make", [pareto(0.999, 0.05, 10.0), learns_its_forgetting(0.1, 10.0, 0.99)])
def test_rivals_use_the_context(make):
    stream = stream_of(data(), ["a"] * 1200, np.arange(1200), 0.0, "steady", 2, 0)
    assert play(make, stream, 0) > references(stream)["best_single"] + 0.15


def test_pareto_matches_discounted_ridge_regression():
    rng = np.random.default_rng(3)
    p, g, ridge = Pareto(1, 2, 0.9, 0.0, 2.0), 0.9, 2.0
    a, b, steps, last = ridge * np.eye(3), np.zeros(3), (0, 1, 4, 5, 9), 0
    for t in steps:  # algorithm 1, lines 18 to 23, without the shortcut for the inverse
        x, y = np.append(1.0, rng.normal(size=2)), rng.normal()
        old = g ** (t + 1 - last)
        a, b, last = old * a + np.outer(x, x), old * b + y * x, t + 1
        p.observe(x, 0, y, t)
    assert np.allclose(p.inverse[0], np.linalg.inv(a)) and np.allclose(p.b[0], b)


def test_pareto_returns_to_a_model_it_left():
    p = Pareto(2, 1, 0.99, 0.6, 1.0)
    x = np.array([1.0, 0.0])
    for t in range(40):
        p.observe(x, t % 2, 1.0 if t % 2 else 0.0, t)
    chosen = []
    for t in range(40, 700):
        a = p.choose(x, t)
        chosen.append(a)
        p.observe(x, a, float(a), t)
    assert chosen[0] == 1 and 0 < chosen.count(0) < 330


@pytest.mark.parametrize("changes", [False, True])
def test_it_learns_how_fast_to_forget(changes):
    rng = np.random.default_rng(5)
    player = LearnsItsForgetting(1, 1, 0.1, 10.0, 1.0)
    for t in range(1500):
        level = (t // 100) % 2 if changes else 0.5
        player.observe(np.array([1.0, 0.0]), 0, level + rng.normal() * 0.1, t)
    typical = float(player._trust() @ player.g)
    assert typical < 0.992 if changes else typical > 0.999


def test_by_topic_keeps_the_questions_and_the_warm_up():
    topics = np.array(list("abc") * 100)
    rows = np.random.default_rng(0).permutation(300)
    out = by_topic(rows, topics, 1)
    assert sorted(out) == sorted(rows) and (out[:WARMUP] == rows[:WARMUP]).all()
    names = topics[out[WARMUP:]]
    assert (names[1:] != names[:-1]).sum() == 2


def test_the_test_data_reader(tmp_path):
    import json
    from experiments.exp40_tougher_rivals.prepare import pool

    def save(task, model, rows):
        folder = tmp_path / task / model
        folder.mkdir(parents=True)
        (folder / "r.json").write_text(json.dumps({"records": [dict(index=i, origin_query=q, score=s, cost=c) for i, q, s, c in rows]}))

    for task in ("t1/test", "t2/test"):
        save(task, "m1", [(1, "p", 1.0, 0.001), (2, "q", 0.0, 0.003)])
        save(task, "m2", [(1, "p", 0.0, 0.01), (2, "q" if task[1] == "1" else "other", 1.0, 0.01)])
        save(task, "free", [(1, "p", 1.0, 0.0), (2, "q", 1.0, 0.0)])
        save(task, "openrouter", [(1, "p", 1.0, 0.1), (2, "q", 1.0, 0.1)])
    prompts, score, cost, topic, models, dropped, _ = pool(str(tmp_path), ["t1/test", "t2/test"], set())
    assert models == ["m1", "m2"] and prompts == ["p", "q", "p"] and dropped == 1
    assert score.tolist() == [[1, 0], [0, 1], [1, 0]] and list(topic) == ["t1/test"] * 2 + ["t2/test"]
    assert cost.mean(0).max() == pytest.approx(5.0) and cost[1, 0] == pytest.approx(3 * cost[0, 0])
