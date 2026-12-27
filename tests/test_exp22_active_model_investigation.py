import math

import pytest

from experiments.exp22_active_model_investigation.run import FAMILIES, PRICE, simulate


def test_never_looking_costs_nothing_when_nothing_changes():
    r = simulate("never", 0.0, "stationary", "linear", PRICE, 1000)
    assert r["probes"] == 0 and r["information"] == 0 and r["loss"] == r["regret"] < 20


def test_total_loss_is_regret_plus_the_price_of_probes():
    r = simulate("periodic", 5, "abrupt_severe", "linear", PRICE, 1000)
    assert r["probes"] == 296
    assert r["loss"] == pytest.approx(r["regret"] + PRICE * r["probes"])


@pytest.mark.parametrize("family", ["periodic", "uncertainty"])
def test_probing_finds_a_severe_change_that_never_looking_misses(family):
    setting = {"periodic": 5, "uncertainty": 0.2}[family]
    looking = simulate(family, setting, "abrupt_severe", "linear", PRICE, 1000)
    never = simulate("never", 0.0, "abrupt_severe", "linear", PRICE, 1000)
    assert looking["identified"] == 1 and never["identified"] == 0 and math.isnan(never["time_to_identify"])
    assert looking["loss"] < 0.3 * never["loss"]


def test_value_of_information_policy_recovers_after_a_change():
    """Regression: with doubt never cleared it kept probing two actions
    and lost about as much as never looking."""
    voi = simulate("voi", 1 / 1000, "abrupt_severe", "linear", PRICE, 1000)
    never = simulate("never", 0.0, "abrupt_severe", "linear", PRICE, 1000)
    assert voi["identified"] == 1 and voi["loss"] < 0.3 * never["loss"]


def test_simulation_is_deterministic():
    a = simulate("random", 0.2, "recurring", "nonlinear", PRICE, 1001)
    assert a == pytest.approx(simulate("random", 0.2, "recurring", "nonlinear", PRICE, 1001), nan_ok=True)
    assert set(FAMILIES) == {"never", "random", "periodic", "uncertainty", "voi"}
