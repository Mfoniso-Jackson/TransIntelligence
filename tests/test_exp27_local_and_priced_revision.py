import pytest

from experiments.exp21_adaptive_model_revision.run import SCENARIOS, governor, run_all
from experiments.exp27_local_and_priced_revision.run import LOCAL_ALPHA, make, register
from transintelligence.meta_intelligence import GovernorConfig
from transintelligence.world_models import FunctionalForm


@pytest.fixture
def registered():
    before = dict(SCENARIOS)
    register()
    yield
    SCENARIOS.clear()
    SCENARIOS.update(before)


def test_local_revision_is_the_default_but_earlier_experiments_keep_the_old_rule():
    assert GovernorConfig().local_alpha == LOCAL_ALPHA
    assert governor(FunctionalForm.LINEAR).config.local_alpha is None


def test_keeping_unchanged_actions_helps_when_one_action_changes(registered):
    conditions = {"local": make(LOCAL_ALPHA), "whole": make(None), "costly": make(LOCAL_ALPHA, 1e9)}
    results = run_all(conditions, ("one_small",), ("linear",), (1000, 1001, 1002, 1003))
    total = {c: sum(r["regret"] for r in results[c, "one_small", "linear"]) for c in conditions}
    assert total["local"] < 0.7 * total["whole"]
    assert all(r["revisions"] == 0 for r in results["costly", "one_small", "linear"])
