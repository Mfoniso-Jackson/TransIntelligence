from experiments.exp34_expecting_drift.players import drifting, play
from experiments.exp35_doubting_unchecked_answers.run import CHANGING, PLAYERS


def test_no_least_doubt_is_experiment_34s_method():
    assert play(drifting(20, least_doubt=0.0), "swaps", 1000, 600) == play(PLAYERS["drift_probe"], "swaps", 1000, 600)


def test_doubting_retries_more_where_the_world_looks_still():
    retries = [sum(play(PLAYERS[c], "still", s, 1500)["retries"] for s in (1000, 1001, 1002)) for c in ("drift_probe", "doubting")]
    assert retries[1] > retries[0]


def test_ten_kinds_change():
    assert len(set(CHANGING)) == 10 and "still" not in CHANGING
