from environments.transworld import NUDGES, LongLivedEnv
from experiments.exp29_long_lived_self_model.run import A_PAIR, PATTERNS, simulate
from transintelligence.meta_intelligence import LearnedSelfModel, SelfAssessment


def answer(from_before=True, checks=5, doubt=0.01):
    return SelfAssessment(from_before, checks, doubt, 0.01)


def lived(**options):
    """A self-model whose answers about "a" always failed and about "b" always held."""
    model = LearnedSelfModel(1.0, 100, **options)
    for _ in range(10):
        model.record({"a": answer(from_before=False), "b": answer(), "c": answer(checks=0, doubt=0.9)}, {"a": 3.0})
    return model


def test_it_learns_which_answers_go_out_of_date():
    new, old = LearnedSelfModel(1.0, 100), lived()
    assert new.prior("a", 0, 0) == new.prior("b", 0, 0) == 0.5
    assert old.prior("b", 0, 0) < 0.2 < 0.8 < old.prior("a", 0, 0)


def test_an_unchecked_answer_teaches_nothing():
    model = lived()
    assert "c" not in model.held and "c" not in model.failed


def test_it_learns_how_wrong_and_for_how_long():
    model = lived()
    assert 2.5 < model.shift < 3.0
    assert abs(model.horizon(1900, 10 ** 6) - 2000 / 11) < 1e-9
    assert model.horizon(1900, 1950) == 50


def test_each_part_of_the_record_can_be_switched_off():
    model = lived(learn_which=False, learn_size=False, learn_lifetime=False)
    assert model.prior("a", 0, 0) == 0.5 and model.shift == 1.0 and model.horizon(1900, 10 ** 6) == 100


def test_only_the_scheduled_actions_change():
    env = LongLivedEnv(PATTERNS["same_two"], 4000, 0)
    assert len(env.effects) == len(env.schedule.change_points) + 1 > 10
    for before, after in zip(env.effects, env.effects[1:]):
        assert {a for a in NUDGES if before[a] != after[a]} == set(A_PAIR)
    first = env.schedule.change_points[0]
    assert env.expected_next(first - 1, 0.0, "large_down") == -2.0 != env.expected_next(first, 0.0, "large_down")


def test_every_condition_runs_and_repeats_exactly():
    for condition in ("learned", "true_errors", "told_changes"):
        first = simulate(condition, "any_one", "linear", 1000, 1500)
        assert first == simulate(condition, "any_one", "linear", 1000, 1500)
        assert first["regret"] > 0
