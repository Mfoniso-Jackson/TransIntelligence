"""Experiment 46's rivals: random exploration on top of our discounted LinUCB."""
from experiments.exp33_transfer.linucb import DiscountedLinUCB
from experiments.exp46_randomised_rivals.rivals import RandomisedLinear


def _within(low, high):
    return high


def _fed(bandit, b_every=1):
    for t in range(200):
        bandit.observe(0.0, "a", 1.0 + 0.1 * (-1) ** t)
        if t % b_every == 0:
            bandit.observe(0.0, "b", 0.0 + 0.1 * (-1) ** t)
    return bandit


def test_no_spread_is_the_greedy_bandit():
    greedy = _fed(DiscountedLinUCB("ab", 0.99, 0.0))
    for shared in (False, True):
        rival = _fed(RandomisedLinear("ab", 0.99, 0.0, shared))
        assert all(rival.choose(0.0, _within) == greedy.choose(0.0, _within) == "a" for _ in range(20))


def test_doubt_makes_it_try_the_worse_action_sometimes():
    for shared in (False, True):
        sure, unsure = _fed(RandomisedLinear("ab", 0.99, 1.0, shared)), RandomisedLinear("ab", 0.99, 1.0, shared)
        for _ in range(20):  # "a" is better known: a shared draw cannot part equally known actions
            unsure.observe(0.0, "a", 1.0)
        unsure.observe(0.0, "b", 0.5)
        assert sum(sure.choose(0.0, _within) == "b" for _ in range(500)) == 0
        assert 0 < sum(unsure.choose(0.0, _within) == "b" for _ in range(500)) < 500


def test_a_shared_draw_cannot_separate_equally_known_actions():
    bandit = RandomisedLinear("ab", 1.0, 50.0, True)
    for t in range(40):
        bandit.observe(0.0, "a", 1.0)
        bandit.observe(0.0, "b", 0.0)
    assert {bandit.choose(0.0, _within) for _ in range(200)} == {"a"}


def test_same_settings_same_choices():
    runs = [[(b := _fed(RandomisedLinear("ab", 0.9, 3.0, False), 50)) and b.choose(0.0, _within) for _ in range(3)] for _ in range(2)]
    assert runs[0] == runs[1]


def test_replicates_and_worlds_have_their_own_draws():
    def draws(first, replicate):
        bandit = RandomisedLinear("ab", 0.99, 1.0, False, replicate)
        bandit.observe(0.0, "a", first)
        return [bandit.rng.random() for _ in range(3)]

    assert draws(1.0, 0) == draws(1.0, 0)
    assert len({tuple(draws(y, r)) for y in (1.0, 2.0) for r in (0, 1)}) == 4
    assert draws(1.0, None) == draws(2.0, None)  # as first reported
