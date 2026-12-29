import math
import os
import random

import pytest

np = pytest.importorskip("numpy")

from experiments.exp34_expecting_drift.players import play  # noqa: E402
from experiments.exp42_authors_code import rivals  # noqa: E402
from experiments.exp42_authors_code.worlds import stateless  # noqa: E402


def policy_plays(policy, means, seed=0):
    """Share of steps on the best option, per tenth; the best changes half way."""
    rng, picks, n = random.Random(seed), [], 4000
    for t in range(n):
        level = means if t < n // 2 else means[::-1]
        a = policy.pick()
        picks.append(level[a] == max(level))
        policy.learn(a, rng.gauss(level[a], 0.5))
    return [sum(picks[i:i + 400]) / 400 for i in range(0, n, 400)]


def test_the_first_change_is_found_where_it_is():
    data = np.array([0.0] * 100 + [1.0] * 100)
    s = rivals.first_change(data, rivals.kl_gauss, 60.0, 1)
    assert s is not None and 40 <= s <= 100
    assert rivals.first_change(np.zeros(200), rivals.kl_gauss, 1.0, 1) is None
    assert rivals.first_change(np.zeros(1), rivals.kl_gauss, 1.0, 1) is None


def test_dal_as_printed_never_explores_at_this_horizon_and_scaled_it_adapts():
    printed = rivals.Dal(1.0, 1.0, 1.0, 4000, 3)
    assert printed.period > 4000
    policy_plays(printed, [0.0, 0.5, 2.0])
    assert printed.restarts == 1
    scaled = rivals.Dal(1.0, 100.0, 0.3, 4000, 3)
    shares = policy_plays(scaled, [0.0, 0.5, 2.0])
    assert scaled.restarts > 1 and shares[4] > 0.8 and shares[9] > 0.8


def test_the_running_average_leaves_an_option_that_fails():
    p = rivals.RunningAverage(0.99, 2)
    for a, y in ((0, 1.0), (1, 0.5)):
        p.learn(a, y)
    assert p.pick() == 0
    for _ in range(50):
        p.learn(0, 0.0)
    assert p.pick() == 1


def test_scales():
    low, width = rivals.onto_unit(2.0, [(0, 0.0), (1, 1.0), (0, 1.0)])
    assert (low, width) == (0.0, 1.0)
    rng = random.Random(1)
    _, width = rivals.onto_noise([(i % 3, 10.0 * (i % 3) + rng.gauss(0, 2)) for i in range(600)])
    assert width == pytest.approx(4.0, rel=0.1)


def test_running_average_plays_in_our_loop():
    n = 1500
    ours, chance = (play(p, stateless("still", n, 3), 3, n)["regret"] for p in (rivals.running_average(1.0), rivals.Player()))
    assert ours < chance / 2


needs_packages = pytest.mark.skipif("EXP42_PACKAGES" not in os.environ, reason="the authors' packages are not here")


@pytest.fixture
def packages():
    rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), os.environ["EXP42_PACKAGES"].split(":")))


@needs_packages
@pytest.mark.parametrize("gaussian", [False, True])
def test_the_quick_test_agrees_with_the_authors(packages, gaussian):
    policy = rivals.authors_glr(gaussian, 1.0, 1.0, 5000, 3)
    rng, found = random.Random(2), 0
    for trial in range(60):
        n, cut, gap = rng.randint(2, 400), rng.randint(1, 400), rng.choice((0.0, 0.2, 0.6))
        policy.all_rewards[0] = [float(rng.random() < (0.2 if t < cut else 0.2 + gap)) for t in range(n)]
        slow = type(policy).__mro__[1].detect_change(policy, 0)
        assert policy.detect_change(0) == slow
        found += slow[0]
    assert 5 < found < 55


@needs_packages
def test_the_authors_policy_adapts(packages):
    shares = policy_plays(rivals.authors_glr(True, 1.0, 1.0, 4000, 3), [0.0, 0.5, 2.0])
    assert shares[4] > 0.8 and shares[9] > 0.8


@needs_packages
def test_the_rebuilt_pareto_learner_chooses_as_the_authors_does(packages):
    from experiments.exp40_tougher_rivals.rivals import Pareto
    rng = np.random.default_rng(0)
    theirs, ours, same = rivals.AuthorsPareto(4, 3, 0.9999, 0.1, 1.0), Pareto(4, 3, 0.9999, 0.1, 1.0), 0
    for t in range(800):
        x = np.append(1.0, rng.normal(size=3))
        a, b = theirs.choose(x, t), ours.choose(x, t)
        same += a == b or t == 0
        y = float(rng.normal(0.1 * a * x[1], 0.3))
        theirs.observe(x, a, y, t)
        ours.observe(x, a, y, t)
    assert same / 800 > 0.98


def test_fresh_routes_share_no_end_with_experiment_38():
    from experiments.exp38_robust_on_new_routes import data as old
    from experiments.exp42_authors_code import data as new
    assert not set(old.ENDS) & set(new.ENDS)
    assert len(new.PAIRS) == 6


def test_stateless_domains_keep_their_changes():
    here = stateless("swaps", 2000, 4).domain
    assert {here.state(t) for t in range(2000)} == {0.0}
    assert len({round(here.expected(t, here.actions[0]), 6) for t in range(2000)}) > 1
