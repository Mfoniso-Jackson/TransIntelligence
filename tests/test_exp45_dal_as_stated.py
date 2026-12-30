import random

import pytest

pytest.importorskip("numpy")

from experiments.exp45_dal_as_stated.run import StatedDal  # noqa: E402


@pytest.mark.parametrize("watch_all, explore", [(True, 10.0), (False, 100.0)])
def test_it_restarts_after_a_change_and_not_without_one(watch_all, explore):
    for changes in (False, True):
        rng, policy, right = random.Random(3), StatedDal(4.0, explore, watch_all, 4000, 3), []
        for t in range(4000):
            level = [0.0, 0.5, 2.0] if t < 2000 or not changes else [2.0, 0.5, 0.0]
            a = policy.pick()
            right.append(level[a] == 2.0)
            policy.learn(a, rng.gauss(level[a], 0.5))
        assert (policy.restarts > 1) == changes
        assert sum(right[-400:]) > 280


def test_only_forced_tries_are_watched_unless_told_otherwise():
    for watch_all in (False, True):
        policy = StatedDal(4.0, 1.0, watch_all, 4000, 3)
        for _ in range(300):
            policy.learn(policy.pick(), 0.0)
        assert sum(map(len, policy.history)) == (300 if watch_all else 3)
