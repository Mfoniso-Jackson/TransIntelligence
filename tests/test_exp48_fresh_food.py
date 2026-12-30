import math
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

from experiments.exp33_transfer.linucb import DiscountedLinUCB
from experiments.exp48_fresh_food import rules
from experiments.exp48_fresh_food.data import WARMUP
from experiments.exp48_fresh_food.shop import FEEDBACK, GRID, Shops, cost, profit, revealed, run, score


def product_line(demand, store=0):
    n = len(demand)
    return {"demand": np.asarray(demand, float), "discount": np.ones(n), "weekday": np.arange(n) % 7, "holiday": np.zeros(n), "store": store}


def noisy(n, level=1.0, seed=0):
    return level * np.random.default_rng(seed).gamma(9, 1 / 9, n)


def test_profit_and_cost_differ_by_what_no_order_can_change():
    d, q = np.random.default_rng(0).random((2, 1000)) * 3
    assert np.allclose(profit(d, q, 0.7) + cost(d, q, 0.7), 0.7 * d)


def test_missed_demand_is_never_told():
    shops = Shops([product_line([1.0] * WARMUP + [5.0, 0.5])])
    sold, out = shops.order(np.array([2.0]))
    assert (sold[0], out[0]) == (2.0, True)
    sold, out = shops.order(np.array([2.0]))
    assert (sold[0], out[0]) == (0.5, False)
    assert shops.known.shape == (1, WARMUP)


@pytest.mark.parametrize("feedback", FEEDBACK)
def test_what_an_evening_tells(feedback):
    order = np.array([GRID[5], GRID[5]])
    demand = np.array([GRID[5] * 2, GRID[5] / 2])
    known, y = revealed(order, np.minimum(demand, order), demand >= order, 0.7, feedback)
    expected = {"own": (1, 1), "smaller": (6, 6), "all": (6, 12)}.get(feedback, (12, 12))
    assert tuple(known.sum(1)) == expected
    truth = profit(demand[:, None], GRID, 0.7)
    exact = known & ((GRID <= order[0] * (1 + 1e-9)) | np.array([[False], [True]]))
    assert np.allclose(y[exact], truth[exact])


def test_an_ended_series_teaches_nothing():
    known, _ = revealed(np.array([np.nan]), np.array([np.nan]), np.array([False]), 0.7, "all")
    assert not known.any()


def test_covering_agrees_with_a_quantile_and_allows_for_sold_out_days():
    values = np.array([[1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    none = np.zeros((1, 10), bool)
    assert rules.covering(values, none, 0.7, 0.2)[0] == 7
    # By hand: 4 was a sell-out, so its share is spread over the six larger days: 3 -> 0.3, then steps of 0.7 / 6.
    hidden = values == 4
    assert rules.covering(values, hidden, 0.7, 0.2)[0] == 8
    assert rules.covering(values, values >= 6, 0.7, 0.2)[0] == pytest.approx(12.0)


def test_batch_linucb_is_the_one_used_before():
    rng = np.random.default_rng(1)
    batch, single = rules.LinUCB("own", 0.95, 1.0), DiscountedLinUCB(range(len(GRID)), 0.95, 1.0)
    batch.start(1)
    for _ in range(300):
        a, y = int(rng.integers(len(GRID))), float(rng.normal())
        known = np.arange(len(GRID))[None] == a
        batch.see(known, np.where(known, y, 0.0))
        single.observe(0.0, a, y)
        assert int(batch.value().argmax()) == single.choose(0.0, lambda low, high: high)


def test_a_window_forgets_completely():
    a, b = rules.LinUCB("all", 1.0, 1.0, 5), rules.LinUCB("all", 1.0, 1.0, 5)
    a.start(1), b.start(1)
    known = np.ones((1, len(GRID)), bool)
    a.see(known, np.full((1, len(GRID)), 50.0))
    for i in range(5):
        for learner in (a, b):
            learner.see(known, np.arange(len(GRID))[None] * (i + 1.0))
    assert np.allclose(a.n, b.n) and np.allclose(a.y, b.y)


STEADY = [product_line(noisy(500, seed=s)) for s in range(6)]
LEARNERS = {
    "quantile": lambda: rules.MovingQuantile(100, 0.2), "step": lambda: rules.Step(0.05),
    "linucb": lambda: rules.LinUCB("guess 1.3", 0.99, 0.3), "window": lambda: rules.LinUCB("guess 1.3", 1.0, 0.3, 100),
    "fixed step": lambda: rules.FixedStep("guess 1.3", 0.03, 0.0), "dal": lambda: rules.OneByOne("guess 1.3", lambda n: rules.Dal(0.4, 1.0, n)),
    "floored": lambda: rules.OneByOne("guess 1.3", rules.ours("floored")), "governor": lambda: rules.OneByOne("guess 1.3", rules.governor),
    "regression": lambda: rules.Regression(100, 0.2, np.zeros(8)),
}


@pytest.mark.parametrize("name", LEARNERS)
def test_every_learner_does_well_when_nothing_changes(name):
    best = np.mean([min(score(np.full((1, 500 - WARMUP), g), [s], 0.7)[0] for g in GRID) for s in STEADY])
    assert score(run(LEARNERS[name](), STEADY, 0.7), STEADY, 0.7).mean() < 1.15 * best


@pytest.mark.parametrize("name", ["quantile", "step", "linucb", "window", "fixed step", "floored"])
def test_and_follows_a_doubling_of_demand(name):
    up = [product_line(np.concatenate([noisy(200, seed=s), noisy(300, 2.0, seed=s + 50)])) for s in range(4)]
    late = run(LEARNERS[name](), up, 0.7)[:, -50:]
    assert 1.7 < np.mean(late) < 3.0


def test_detect_and_restart_rules_out_and_starts_again():
    rule = rules.DetectAndRestart(0.1)
    change = [product_line(np.concatenate([noisy(250), noisy(250, 3.0, seed=1)]))]
    orders = run(rule, change, 0.7)[0]
    assert orders[0] == GRID[-1] or orders[:20].max() < GRID[-1]
    assert orders[180:215].mean() < 2.0 and orders[230:300].max() == GRID[-1]  # small orders, then everything open again
    assert rules.strict_width(1.0, 100) == pytest.approx(math.sqrt(math.log(2e6)))


def test_regression_learns_the_weekday():
    n = 400
    day = np.arange(n) % 7
    d = np.where(day == 5, 2.0, 1.0) * np.random.default_rng(3).gamma(100, 0.01, n)
    series = [product_line(d)]
    orders = run(rules.Regression(28, 0.2, rules.fit(series)), series, 0.7, on_grid=False)[0]
    busy = day[WARMUP:] == 5
    assert orders[busy].mean() == pytest.approx(2.0, abs=0.25) and orders[~busy].mean() == pytest.approx(1.05, abs=0.15)


def test_held_out_stores_stay_closed_without_a_design(tmp_path):
    done = subprocess.run([sys.executable, "experiments/exp48_fresh_food/data.py", "none.parquet", str(tmp_path / "x.npz"), "held out"],
                          capture_output=True, text=True)
    assert done.returncode and "stay closed" in done.stderr
