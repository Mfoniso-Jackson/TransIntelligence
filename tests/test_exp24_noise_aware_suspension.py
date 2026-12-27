from experiments.exp21_adaptive_model_revision.run import governor
from experiments.exp24_noise_aware_suspension.run import ALPHA, BURSTS, CONDITIONS, register_scenarios
from experiments.exp21_adaptive_model_revision.run import run_all
from transintelligence.meta_intelligence import GovernorConfig
from transintelligence.world_models import FunctionalForm

SEEDS = (1000, 1001, 1002, 1003)


def total(results, condition, scenario):
    return sum(r["regret"] for r in results[condition, scenario, "linear"])


def test_the_new_rule_cuts_burst_losses_and_keeps_the_gain_after_change():
    register_scenarios()
    conditions = {c: CONDITIONS[c] for c in ("consistent", "magnitude", "never_suspends")}
    results = run_all(conditions, (*BURSTS, "abrupt_severe"), ("linear",), SEEDS)
    for burst in BURSTS:
        assert total(results, "consistent", burst) < 0.5 * total(results, "magnitude", burst)
    assert total(results, "consistent", "abrupt_severe") < total(results, "never_suspends", "abrupt_severe")


def test_the_new_rule_is_the_default_but_experiment_21_keeps_the_old_one():
    assert GovernorConfig().suspend_alpha == ALPHA
    assert governor(FunctionalForm.LINEAR).config.suspend_alpha is None
