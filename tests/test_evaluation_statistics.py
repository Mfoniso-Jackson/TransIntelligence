import random

import pytest

from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval


def test_interval_contains_the_mean_and_narrows_with_data():
    rng = random.Random(0)
    small, large = [rng.gauss(5, 1) for _ in range(10)], [rng.gauss(5, 1) for _ in range(1000)]
    a, b = mean_confidence_interval(small), mean_confidence_interval(large)
    assert a[0] < sum(small) / 10 < a[1]
    assert b[1] - b[0] < (a[1] - a[0]) / 3


def test_paired_comparison_finds_a_consistent_difference_hidden_by_seed_variance():
    rng = random.Random(1)
    base = [rng.gauss(0, 100) for _ in range(20)]
    result = compare_paired([b - 1 + rng.gauss(0, 0.5) for b in base], base)
    assert result.p_value < 0.001 and result.high < 0


def test_no_difference_is_not_significant():
    assert compare_paired([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]).p_value == 1.0


def test_p_value_matches_exact_enumeration():
    # All five differences share a sign: only 2 of 32 sign patterns are as extreme.
    assert compare_paired([1, 2, 3, 4, 5], [0] * 5).p_value == pytest.approx(2 / 32, abs=0.005)
    # Eleven pairs span two lookup tables.
    assert compare_paired([1] * 11, [0] * 11).p_value == pytest.approx(2 / 2048, abs=0.0007)


def test_default_resolution_survives_correction_for_a_large_family():
    p = compare_paired([1.0] * 20, [0.0] * 20).p_value
    assert holm_adjust([p] * 140)[0] < 0.01


def test_holm_adjustment():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.9, 0.9]) == [1.0, 1.0]


def test_mismatched_samples_are_refused():
    with pytest.raises(ValueError):
        compare_paired([1.0], [1.0, 2.0])
