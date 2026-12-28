import random

from environments.transworld import LongLivedEnv
from experiments.exp29_long_lived_self_model.run import PATTERNS
from transintelligence.meta_intelligence import PerActionConfig, PerActionGovernor
from transintelligence.prediction import Transition

ACTIONS = ("a", "b", "c")


def live(changes, noise=0.3, seed=0, every=200):
    """`changes(rng, shape)` alters one action's [effect, slope] in place."""
    governor, rng = PerActionGovernor(config=PerActionConfig(learn_moves=True)), random.Random(seed)
    shapes = {"a": [2.0, 1.0], "b": [0.0, 1.0], "c": [-1.0, 1.0]}
    for t in range(15 * every):
        if t and t % every == 0:
            changes(rng, shapes[rng.choice(ACTIONS)])
        s, a = rng.uniform(-3, 3), rng.choice(ACTIONS)
        governor.observe(Transition(s, a, shapes[a][1] * s + shapes[a][0] + rng.gauss(0, noise), t))
    return governor, shapes


def move(rng, shape): shape[0] += rng.choice((-1.5, 1.5))
def tilt(rng, shape): shape[1] = 1.6 if shape[1] < 1.0 else 0.4


def test_it_learns_that_changes_are_moves():
    governor, _ = live(move)
    assert governor.move_probability() > 0.8


def test_it_learns_that_changes_are_not_moves():
    governor, shapes = live(tilt)
    assert governor.move_probability() < 0.3
    for a, (effect, slope) in shapes.items():
        assert abs(governor.predict(2.0, a).mean - 2 * slope - effect) < 0.5


def test_it_starts_undecided_and_stays_so_while_nothing_changes():
    governor, _ = live(lambda rng, shape: None)
    assert not governor.revised and governor.move_probability() == 0.5


def test_each_change_is_counted_once_at_most():
    governor, _ = live(move)
    assert governor.moves + governor.others - 2 <= len(governor.revisions) + 1e-9


def test_few_or_noisy_outcomes_say_nothing_about_the_kind_of_change():
    governor = PerActionGovernor(config=PerActionConfig(learn_moves=True))
    rng = random.Random(1)
    before = [Transition(s, "a", s + rng.gauss(0, 30), i) for i, s in enumerate(rng.uniform(-3, 3) for _ in range(200))]
    after = [Transition(s, "a", -s + rng.gauss(0, 30), 200 + i) for i, s in enumerate(rng.uniform(-3, 3) for _ in range(4))]
    governor._noise = lambda: 30.0
    assert abs(governor._evidence_of_move(before, after)) < 0.05
    assert governor._evidence_of_move(before, after[:2]) == 0.0


def test_mixed_worlds_contain_both_kinds_and_pure_ones_are_unchanged():
    env = LongLivedEnv(PATTERNS["same_two"], 8000, 0, tilts=0.5)
    pairs = list(zip(zip(env.effects, env.slopes), zip(env.effects[1:], env.slopes[1:])))
    kinds = [(e1 != e2, s1 != s2) for (e1, s1), (e2, s2) in pairs]
    assert set(kinds) == {(True, False), (False, True)}
    pure = LongLivedEnv(PATTERNS["same_two"], 8000, 0, tilts=False)
    assert pure.effects == LongLivedEnv(PATTERNS["same_two"], 8000, 0).effects and len(set(map(str, pure.slopes))) == 1


def test_a_change_already_in_the_record_is_not_evidence_about_itself():
    governor = PerActionGovernor(config=PerActionConfig(learn_moves=True))
    rng = random.Random(2)
    for t in range(150):
        s = rng.uniform(-3, 3)
        governor.observe(Transition(s, "a", s + (2.0 if t < 100 else -1.0) + rng.gauss(0, 0.3), t))
    own = governor._actions["a"]
    assert own.checked and governor.moves > 1.0          # its one change has been entered,
    assert governor.move_probability() > 0.5
    assert abs(governor._prior_for(own) - 0.5) < 1e-9    # and is left out when it is judged again
