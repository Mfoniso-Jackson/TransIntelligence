from experiments.exp21_adaptive_model_revision import run as exp21
from experiments.exp28_self_model.run import register
from experiments.exp29_long_lived_self_model.run import simulate
from experiments.exp30_per_action_governor.run import per_action
from experiments.exp32_self_model_per_action.run import short_condition


def test_the_self_model_retries_and_keeps_its_record_on_the_per_action_governor():
    alone = simulate("governor", "same_two", "linear", 1000, 2500, make=per_action())
    learned = simulate("learned", "same_two", "linear", 1000, 2500, make=per_action())
    assert alone["retries"] == 0 < learned["retries"] < 1000
    assert learned == simulate("learned", "same_two", "linear", 1000, 2500, make=per_action())


def test_the_short_scenarios_tell_the_self_model_about_revisions():
    choose, scenarios, built = exp21.choose, dict(exp21.SCENARIOS), []
    try:
        register()

        def make(form, schedule):
            built.append(short_condition("learned")(form, schedule))
            return built[-1]

        exp21.simulate(make, "recurring", 0.0, 1000)
    finally:
        exp21.choose = choose
        exp21.SCENARIOS.clear()
        exp21.SCENARIOS.update(scenarios)
    assert built[0].investigator.self_model.revisions == len(built[0].revisions) > 0
    assert built[0].investigator.total_steps == 1600
