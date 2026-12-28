import random

import pytest

from environments.domains.generated import KINDS, LATER_KINDS, GeneratedDomain
from experiments.exp29_long_lived_self_model.run import simulate as home_simulate
from experiments.exp30_per_action_governor.run import per_action
from experiments.exp33_transfer import run as exp33
from experiments.exp33_transfer.linucb import DiscountedLinUCB
from experiments.exp34_expecting_drift.players import (
    SELF_MODEL, Player, SlidingWindowLinUCB, discounted, drifting, play,
)


@pytest.mark.parametrize("kind", KINDS + LATER_KINDS)
def test_a_generated_domain_repeats_exactly_and_outcomes_average_to_expectation(kind):
    a, b = GeneratedDomain(kind, 4000, 7), GeneratedDomain(kind, 4000, 7)
    rng, errors = random.Random(0), []
    for t in range(4000):
        action = rng.choice(a.actions)
        y = a.step(t, action)
        assert y == b.step(t, action) and a.state(t) == b.state(t)
        errors.append(y - a.expected(t, action))
    assert abs(sum(errors) / len(errors)) < 0.08


def test_only_the_still_kind_never_changes():
    for kind in KINDS + LATER_KINDS:
        d = GeneratedDomain(kind, 3000, 8)
        d.states = [0.5] * 3000
        moved = any(abs(d.expected(0, a) - d.expected(t, a)) > 1e-9 for a in d.actions for t in range(0, 3000, 50))
        assert moved == (kind != "still")


def test_the_shared_loop_reproduces_earlier_experiments():
    # Experiment 29's loop plans for its full 8000 trials however few are played.
    present = Player(models=SELF_MODEL.models, investigator=lambda utility, n: SELF_MODEL.investigator(utility, 8000))
    assert play(present, "home/any_one/linear", 1000, 1500)["regret"] == \
        home_simulate("learned", "any_one", "linear", 1000, 1500, make=per_action())["regret"]
    assert play(discounted(*exp33.HOME), "sources", 1000, 600)["regret"] == exp33.simulate("linucb_home", "sources", 1000, 600)["regret"]


def test_a_window_counts_only_its_own_outcomes():
    rng = random.Random(1)
    rows = [(rng.uniform(-3, 3), rng.choice("ab"), rng.gauss(0, 1)) for _ in range(300)]
    windowed, fresh = SlidingWindowLinUCB("ab", 50, 1.0), DiscountedLinUCB("ab", 1.0, 1.0)
    for row in rows:
        windowed.observe(*row)
    for row in rows[-50:]:
        fresh.observe(*row)
    for a in "ab":
        assert windowed.sums[a] == pytest.approx(fresh.sums[a], abs=1e-9)


@pytest.mark.parametrize("player", (Player(), drifting(10), drifting(None)))
def test_players_repeat_exactly(player):
    assert play(player, "swaps", 5, 400) == play(player, "swaps", 5, 400)
