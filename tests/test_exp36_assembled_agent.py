from dataclasses import replace
from statistics import mean

import pytest

from environments.domains.lasting import CHANGES, CONTROLS, SOURCES, WORLDS, LastingWorld
from experiments.exp36_assembled_agent.players import FULL, Outside, play


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("kind", CHANGES + CONTROLS)
def test_a_seed_is_one_world_and_even_blind_ordering_stays_bounded(world, kind):
    a, b = (LastingWorld(world, kind, 400, 5) for _ in range(2))
    for step in range(400):
        assert [o.value for o in a.observe()] == [o.value for o in b.observe()]
        action = a.actions[step % 4]
        a.act(action)
        b.act(action)
        assert -20 < a.state < 60  # the planning range is narrower; good play stays inside it


def test_controls_remove_what_they_claim_to():
    still, undriven, free = (LastingWorld("stock", k, 2000, 1) for k in CONTROLS)
    assert all(len(set(path)) == 1 for path in still.success.values())
    assert still.driver(0) == still.driver(1999)
    assert undriven.push() == 0.0
    assert set(free.prices.values()) == {0.0}
    changing = LastingWorld("stock", "drift", 2000, 1)
    assert changing.driver(0) != changing.driver(1999)
    assert set(changing.levels) == set(SOURCES)


@pytest.mark.parametrize("player", [FULL, replace(FULL, models="governor", useful_for=None), Outside("everything", (0.99, 0.25)),
                                    Outside("linucb", (0.99, 0.25)), Outside("q", (0.1, 0.05))])
def test_every_player_plays_and_repeats_itself(player):
    first = play(player, "upkeep", "drift", 1000, 300)
    assert first == play(player, "upkeep", "drift", 1000, 300)


def test_the_agent_lands_between_random_and_the_truth():
    rewards = {n: mean(play(p, "upkeep", "still", s, 700)["reward"] for s in (1000, 1001))
               for n, p in (("agent", FULL), ("truth", Outside("truth")), ("random", Outside("random")))}
    assert rewards["random"] < rewards["agent"] <= rewards["truth"] + 5
    assert (rewards["truth"] - rewards["agent"]) < 0.25 * (rewards["truth"] - rewards["random"])
