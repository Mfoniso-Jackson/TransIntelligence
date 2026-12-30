import json

import pytest

pytest.importorskip("numpy")

from experiments.exp44_ripe_atlas import data, run  # noqa: E402
from experiments.exp44_ripe_atlas.fetch import ANCHORS  # noqa: E402


def test_test_groups_are_disjoint_and_were_not_screened():
    ids = [a[0] for a in json.loads(ANCHORS.read_text())]
    assert len(set(ids)) == len(ids) == 565
    used = [i for first, last in run.GROUPS for i in range(first, last)]
    assert len(used) == len(set(used)) == 160 and min(used) == 12


def _pings(n=4000):
    ends = {(a, b): 100.0 for a in (1, 9) for b in (1, 9) if a != b}
    legs = {pair: ms for r in (2, 3, 4, 5) for pair, ms in (((1, r), 40.0 + r), ((r, 9), 40.0))}
    return {pair: [ms] * n for pair, ms in (ends | legs).items()}


def test_routes_add_the_two_pings_of_the_same_slot():
    pings = _pings()
    pings[2, 9][7] = None
    found = data.routes(pings, 1, 9)
    assert found["direct"][0] == 100.0 and found["via 3"][0] == 83.0
    assert found["via 2"][7] is None and found["via 2"][8] == 82.0


def test_a_run_starts_after_the_screening_days_and_skips_gaps():
    pings = _pings()
    pings[1, 9][data.HEAD + 5] = None
    here = data.run_for(data.routes(pings, 1, 9))
    assert here.actions[0] == "via 2" and here.domain.n_steps == 4000 - data.HEAD - 1
    assert data.references(here, 60)["best_single"] == 0.0


def test_too_little_data_gives_no_run():
    pings = _pings()
    pings[1, 9] = [None] * 4000  # direct is left out
    assert "direct" not in data.run_for(data.routes(pings, 1, 9)).actions
    for r in (2, 3):
        pings[1, r][data.HEAD:] = [None] * (4000 - data.HEAD)
    assert data.run_for(data.routes(pings, 1, 9)) is None
    assert data.run_for({}) is None
