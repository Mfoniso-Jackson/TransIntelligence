import csv
import math
import random
from statistics import mean

import pytest

from experiments.exp34_expecting_drift.players import Away, Player, drifting, play
from experiments.exp37_real_data.data import LINKS, STEPS_PER_BLOCK, Recorded, click_blocks, link_blocks, read_links
from experiments.exp37_real_data.rivals import ChangeDetectingUCB, MovingAverage
from experiments.exp37_real_data.run import hindsight, players


def recorded(n=4000, switch=2000, seed=0, noise=0.5):
    """Option a is best (lowest) until `switch`, then b."""
    rng = random.Random(seed)
    levels = {"a": [1.0 if t < switch else 3.0 for t in range(n)], "b": [2.0] * n, "c": [2.5] * n}
    return Away(Recorded({k: [rng.gauss(x, noise) for x in v] for k, v in levels.items()}, levels, -1.0))


def test_every_player_finds_the_new_best_option():
    for name, player in players(4000).items():
        regret = play(player, recorded(), 1, 4000)["regret"] / 3900
        if name == "random":
            assert regret == pytest.approx(2 / 3, abs=0.05)  # (0 + 1 + 1.5) / 3, then (1 + 0 + 0.5) / 3
        elif name != "no_drift":
            assert regret < 0.25, name


def test_the_change_detector_restarts_once_for_one_change_and_not_for_none():
    for switch, changes in ((2000, 1), (4000, 0)):
        bandits = []
        play(Player(bandit=lambda actions: bandits.append(ChangeDetectingUCB(actions, 4000)) or bandits[0]), recorded(switch=switch), 1, 4000)
        assert bandits[0].changes == changes


def test_moving_average_follows_the_last_outcomes():
    m = MovingAverage(("a", "b"), 0.0, 0.5)
    for a, y in (("a", 1.0), ("b", 2.0), ("a", 5.0)):
        m.observe(0.0, a, y)
    assert m.level == {"a": 3.0, "b": 2.0}
    assert m.choose(0.0, lambda low, high: -high) == "b"


def test_hindsight_references():
    r = hindsight(recorded())
    assert r["best_single"] == pytest.approx(0.5, abs=0.02)      # b throughout: 1 worse, half of the time
    assert r["last_hours_best"] < 0.15
    assert r["level"] == pytest.approx(1.5, abs=0.03)


def test_links_are_read_cleaned_and_scored_on_hourly_medians(tmp_path):
    rng = random.Random(1)
    for i, link in enumerate(LINKS):
        with open(tmp_path / f"us-east-1_{link}.10s", "w", newline="") as f:
            for t in range(STEPS_PER_BLOCK * 6 // 10):
                csv.writer(f).writerow((1000 + t, 96, 0 if t == 5 else 500 + 10 * i + rng.randint(-5, 5), 0, 0))
    links = read_links(tmp_path)
    assert all(1005 not in v for v in links.values())
    blocks = link_blocks(links)
    assert sorted(blocks) == [(z, 0) for z in "abcdef"]
    here = blocks["c", 0]
    assert set(here.actions) == {"a2c", "b2c", "c2d", "c2e", "c2f"}
    assert here.regret(50, "a2c") == 0.0
    assert here.regret(50, "c2d") == pytest.approx(10 * (LINKS.index("c2d") - LINKS.index("a2c")), abs=2)
    assert here.step(0, "a2c") == pytest.approx(math.log(510), abs=0.02)


def test_clicks_are_thinned_fairly_and_keep_their_rates():
    rng = random.Random(2)
    clicks = {tag: sorted((rng.randrange(10 ** 6), int(rng.random() < p)) for _ in range(n)) for tag, p, n in (("x", 0.3, 9000), ("y", 0.1, 3000))}
    blocks = click_blocks(clicks, 3)
    assert sum(b.domain.n_steps for b in blocks.values()) == pytest.approx(3000, abs=20)
    for tag, p in (("x", 0.3), ("y", 0.1)):
        assert mean(v for b in blocks.values() for v in b.domain.outcomes[tag]) == pytest.approx(p, abs=0.03)
    assert blocks[0].regret(0, "x") == 0.0


def test_a_player_sees_only_the_outcome_of_its_choice():
    here, asked = recorded(), []
    here.step = lambda t, a, real=here.step: asked.append((t, a)) or real(t, a)
    play(drifting(20, least_doubt=3e-3), here, 1, 500)
    assert [t for t, _ in asked] == list(range(500))
