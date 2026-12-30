from experiments.exp34_expecting_drift.players import WARMUP, play
from experiments.exp38_robust_on_new_routes import data as first
from experiments.exp42_authors_code import data as second
from experiments.exp43_never_locked_out import data, run
from experiments.exp43_never_locked_out.worlds import simulated_routes


def test_no_end_was_an_end_before():
    assert not set(data.ENDS) & (set(first.ENDS) | set(second.ENDS))
    assert len(data.PAIRS) == 6


def test_the_early_spell_hits_the_best_option_near_the_end_of_the_warm_up():
    for seed in range(5):
        d = simulated_routes(seed, 3000, True).domain
        best = min(d.actions, key=lambda a: d.levels[a][0])
        before, after = d.levels[best][WARMUP - 21], max(d.levels[best][WARMUP - 20:WARMUP + 21])
        assert after > before + 0.04


def test_the_floor_undoes_a_lock_out():
    def total(name):
        return sum(play(run.PLAYERS[name], simulated_routes(s, 8000, True), s, 8000)["regret"] for s in (1005, 1010))
    assert total("robust floored") < 0.4 * total("robust")
