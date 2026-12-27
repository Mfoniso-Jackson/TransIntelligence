import pytest

from environments.transworld import NUDGES, RegimeSchedule, ScheduledRegimeEnv
from experiments.exp22_active_model_investigation.run import EXP21_SCENARIOS, FAMILIES, PRICE, simulate
from experiments.exp25_learning_to_investigate.run import register
from transintelligence.meta_intelligence import LearningInvestigator
from transintelligence.prediction import Prediction, Transition

ACTIONS = ("a", "b", "c")


class Models:
    def __init__(self, offset=0.0, inherited=()):
        self.offset, self.inherited = offset, inherited

    def known_actions(self): return set(ACTIONS)

    def predict(self, state, action):
        return Prediction(action, state + self.offset, 0.3, 0.05, inherited=action in self.inherited)


def make(hazard=1 / 500):
    investigator = LearningInvestigator(0.5, lambda x: -x * x, hazard, 1.0, 5000)
    investigator.propose(0.0, Models(), ACTIONS, 0)
    return investigator


def see(investigator, action, error, time):
    investigator.observe(Prediction(action, 0.0, 0.3), Transition(0.0, action, error, time))


def test_the_rate_falls_while_nothing_changes_and_rises_when_things_do():
    calm, busy = make(), make()
    calm.change_probability("a", 2000)
    for t in range(200, 2001, 200):
        see(busy, "a", 4.0, t)
        busy.revised(Models(4.0), ACTIONS, t)
    assert calm.hazard < 0.25 / 500 < 1 / 500 < busy.hazard


def test_reassurance_about_one_action_carries_over_only_if_changes_are_shared():
    def doubt_about_b(shared):
        investigator = make()
        investigator.shared = shared
        before = investigator.change_probability("b", 300)
        for t in range(300, 304):
            see(investigator, "a", 0.0, t)
        return investigator.change_probability("b", 304) / before
    assert doubt_about_b(1.0) < 0.2 < 0.9 < doubt_about_b(0.0)


def test_it_learns_whether_changes_are_shared():
    together, alone = make(), make()
    for investigator, others in ((together, 4.0), (alone, 0.0)):
        for t in range(200, 1001, 200):
            for action, error in (("a", 4.0), ("b", others), ("c", others)):
                see(investigator, action, error, t)
            investigator.revised(Models(4.0), ACTIONS, t)
    assert together.shared > 0.7 and alone.shared < 0.3


def test_it_learns_how_large_changes_are():
    investigator = make()
    see(investigator, "a", 4.0, 100)
    investigator.revised(Models(4.0), ACTIONS, 100)
    assert 2.0 < investigator.shift_sigma <= 4.0


def test_doubt_stays_with_actions_the_new_model_has_not_learned():
    investigator = make()
    for action in ACTIONS:
        see(investigator, action, 4.0, 100)
    investigator.revised(Models(4.0, inherited=("b",)), ACTIONS, 100)
    assert investigator.change_probability("a", 101) < 0.05 and investigator.change_probability("b", 101) > 0.9
    investigator.variance(Prediction("b", 0.0, 0.3), 102)     # answered by the new model itself
    assert investigator.change_probability("b", 102) < 0.05


def test_probabilities_stay_valid_under_conflicting_evidence():
    investigator = make(hazard=0.05)
    for t in range(1, 200):
        see(investigator, ACTIONS[t % 3], 50.0 if t % 4 == 0 else 0.0, t)
        assert all(0.0 <= investigator.change_probability(a, t) <= 1.0 + 1e-9 for a in ACTIONS)


def test_a_zero_rate_is_refused():
    with pytest.raises(ValueError):
        LearningInvestigator(0.5, abs, 0.0, 1.0, 100)


def test_a_schedule_can_change_one_action_only():
    env = ScheduledRegimeEnv(RegimeSchedule("s", lambda t: -1.0, affected=frozenset({"large_down"})), 2, 0)
    assert env.expected_next(1, 0.0, "large_down") == -NUDGES["large_down"]
    assert env.expected_next(1, 0.0, "small_up") == NUDGES["small_up"]


@pytest.fixture
def registered():
    """Registers experiment 25's additions for one test only."""
    before = dict(FAMILIES), dict(EXP21_SCENARIOS)
    register()
    yield
    for table, contents in zip((FAMILIES, EXP21_SCENARIOS), before):
        table.clear()
        table.update(contents)


def test_learning_pays_less_to_watch_a_world_that_does_not_change(registered):
    learn = simulate("learn", 1 / 1000, "stationary", "linear", PRICE, 1000)
    fixed = simulate("voi", 1 / 2000, "stationary", "linear", PRICE, 1000)
    assert learn["probes"] < 0.6 * fixed["probes"]
    assert simulate("learn", 1 / 1000, "abrupt_severe", "linear", PRICE, 1000)["identified"] == 1
