import pytest

from experiments.exp21_adaptive_model_revision.run import SCENARIOS, run_all
from experiments.exp26_local_and_costly_revision.run import CONDITIONS, LOCAL


@pytest.fixture
def local_scenarios():
    before = dict(SCENARIOS)
    SCENARIOS.update(LOCAL)
    yield
    SCENARIOS.clear()
    SCENARIOS.update(before)


def test_the_governor_handles_a_change_to_one_action(local_scenarios):
    conditions = {c: CONDITIONS[c] for c in ("governor", "A_never_adapts", "C_cusum_recalibrated")}
    results = run_all(conditions, ("one_large",), ("linear",), (1000, 1001, 1002, 1003))
    regret = {c: sum(r["regret"] for r in results[c, "one_large", "linear"]) for c in conditions}
    assert regret["governor"] < 0.5 * regret["A_never_adapts"]
    assert regret["governor"] < regret["C_cusum_recalibrated"]
    assert all(r["revisions"] >= 1 for r in results["governor", "one_large", "linear"])
