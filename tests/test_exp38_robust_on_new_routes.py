from experiments.exp37_real_data.data import STEPS_PER_BLOCK
from experiments.exp38_robust_on_new_routes.data import SCREENING_BLOCKS, routes, split
from experiments.exp38_robust_on_new_routes.worlds import simulated_links


def test_routes_add_the_two_legs_only_where_both_were_measured():
    links = {("A", "B"): {0: 100.0, 1: 101.0}, ("B", "A"): {0: 99.0},
             ("A", "R"): {0: 40.0, 1: 41.0}, ("B", "R"): {1: 50.0, 2: 51.0}, ("A", "Q"): {0: 1.0}}
    assert routes(links, "A", "B") == {"direct": {0: 100.0, 1: 101.0}, "via R": {1: 91.0}}


def test_the_shortlist_sees_only_the_first_days_and_play_starts_after_them():
    first, end = SCREENING_BLOCKS * STEPS_PER_BLOCK, (SCREENING_BLOCKS + 1) * STEPS_PER_BLOCK
    options = {"early": {t: 100.0 if t < first else 900.0 for t in range(0, end)},
               "steady": {t: 200.0 for t in range(0, end)},
               "late": {t: 500.0 if t < first else 10.0 for t in range(0, end)}}
    chosen, blocks = split(options, 0, n_options=2)
    assert chosen == ["early", "steady"]
    assert list(blocks) == [SCREENING_BLOCKS]
    assert blocks[SCREENING_BLOCKS].domain.n_steps == STEPS_PER_BLOCK
    assert blocks[SCREENING_BLOCKS].regret(0, "early") == 700.0


def test_simulated_tails_are_long_only_when_asked_for():
    for tail in (False, True):
        here = simulated_links(1, 5000, tail, 1500)
        worst = max(here.domain.outcomes[a][t] - here.domain.levels[a][t] for a in here.actions for t in range(5000))
        assert (worst > 0.5) is tail
