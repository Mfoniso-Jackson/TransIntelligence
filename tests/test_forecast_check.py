import importlib.util

import pytest

np = pytest.importorskip("numpy")
from experiments.forecast_check import methods as M  # noqa: E402
from experiments.forecast_check import run, score  # noqa: E402


def shop(days=500, sold=None):
    day = np.arange(20000, 20000 + days)
    return {"store": np.ones(days, int), "day": day, "sold": np.full(days, 2.0) if sold is None else sold(day), "complete": np.ones(days, bool),
            "price": np.ones(days), "holiday": np.zeros(days)}


def test_methods_never_see_the_week_they_forecast():
    seen = []

    def spy(past, ahead):
        assert "sold" not in ahead and past["day"].max() < ahead["day"].min()
        seen.append(ahead["day"])
        return np.zeros(len(ahead["day"]))

    s = shop()
    _, actual, _ = score.one_shop((s, {"spy": spy}))
    days = np.concatenate(seen)
    assert len(days) == len(set(days.tolist())) == len(actual) == score.ORIGINS * M.HORIZON
    assert days.max() == s["day"][-1]


def test_days_with_a_sell_out_are_neither_used_nor_scored():
    s = shop()
    s["complete"][::3] = False
    s["sold"][::3] = 1000.0
    _, actual, forecasts = score.one_shop((s, M.SIMPLE))
    assert actual.max() == 2.0
    assert all(np.allclose(f, 2.0) for f in forecasts.values())


def test_weekday_average_learns_a_weekly_pattern():
    s = shop(sold=lambda d: 1.0 + 3.0 * (d % 7 == 2))
    _, actual, f = score.one_shop((s, M.SIMPLE))
    assert score.error(actual, f["same day last week"]) == 0
    assert score.error(actual, f["average of 7 days, weekday"]) < 0.3 * score.error(actual, f["average of 7 days"])


def test_error_and_verdict():
    assert score.error(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == 50
    assert run.verdict({"more": -6, "low": -9, "high": -3}) == "the tool earns its place"
    assert run.verdict({"more": -3, "low": -4, "high": -2}).startswith("no clear")
    assert run.verdict({"more": 6, "low": 1, "high": 9}) == "keep the average"


@pytest.mark.skipif(not importlib.util.find_spec("statsforecast"), reason="needs statsforecast")
def test_ets_counts_days_across_a_gap():
    s = shop(sold=lambda d: 1.0 + 3.0 * (d % 7 == 2))
    s["complete"][-7:-4] = False
    _, actual, f = score.one_shop((s, {"ets": M.ets}))
    assert score.error(actual, f["ets"]) < 1
