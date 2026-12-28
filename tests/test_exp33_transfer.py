import math
import random

import pytest

from environments.domains import DOMAINS
from environments.domains.interface import regret
from experiments.exp33_transfer.linucb import DiscountedLinUCB, closest_to_zero, home_regret
from experiments.exp33_transfer.run import simulate
from transintelligence.domains.scaling import REFERENCE_OUTCOME_SD, ScalingAdapter


@pytest.mark.parametrize("name", DOMAINS)
def test_a_domain_repeats_exactly_and_scores_sensibly(name):
    runs = []
    for _ in range(2):
        domain, rng, seen = DOMAINS[name](300, 5), random.Random(0), []
        for t in range(300):
            losses = [regret(domain, t, a) for a in domain.actions]
            assert min(losses) == 0.0 and max(losses) > 0.0
            seen.append((domain.state(t), domain.step(t, rng.choice(domain.actions))))
        runs.append(seen)
    assert runs[0] == runs[1]


@pytest.mark.parametrize("name", DOMAINS)
def test_outcomes_average_to_what_the_domain_says_it_expects(name):
    domain, errors = DOMAINS[name](6000, 6), []
    for t in range(6000):
        a = domain.actions[t % len(domain.actions)]
        expected = domain.expected(t, a)
        errors.append(domain.step(t, a) - expected)
    sd = math.sqrt(sum(e * e for e in errors) / len(errors))
    assert abs(sum(errors) / len(errors)) < 4 * sd / math.sqrt(len(errors))


def test_the_other_travellers_leave_a_route_that_loses_capacity():
    domain = DOMAINS["congestion"](1000, 7)
    busiest = max(domain.count, key=domain.count.get)
    before = domain.count[busiest]
    for t in range(300):
        domain.incident[busiest] = 0.4
        domain.step(t, domain.actions[0])
    assert domain.count[busiest] < 0.8 * before and sum(domain.count.values()) == domain.OTHERS


def test_the_adapter_gives_a_warm_up_the_home_scale_and_keeps_order():
    rng = random.Random(1)
    states, outcomes = [rng.random() for _ in range(60)], [rng.uniform(100, 101) for _ in range(60)]
    adapter = ScalingAdapter.from_warm_up(states, outcomes)
    scaled = [adapter.outcome(y) for y in outcomes]
    assert abs(sum(scaled)) < 1e-6 and abs(math.sqrt(sum(y * y for y in scaled) / 60) - REFERENCE_OUTCOME_SD) < 1e-9
    assert adapter.outcome(101) > adapter.outcome(100)
    assert ScalingAdapter.from_warm_up([1.0, 1.0], [2.0, 2.0]).outcome(3.0) == 1.0


def test_linucb_matches_the_matrix_formula():
    rng, g = random.Random(2), 0.9
    bandit, data = DiscountedLinUCB(("a", "b"), g, 1.0), []
    for _ in range(30):
        x, a = rng.uniform(-2, 2), rng.choice("ab")
        y = x + rng.gauss(0, 1)
        bandit.observe(x, a, y)
        data.append((x, a, y))
    w = [(g ** (len(data) - 1 - i), x, y) for i, (x, a, y) in enumerate(data) if a == "a"]
    n, sx, sxx = sum(v for v, _, _ in w) + 0.1, sum(v * x for v, x, _ in w), sum(v * x * x for v, x, _ in w) + 0.1
    sy, sxy = sum(v * y for v, _, y in w), sum(v * x * y for v, x, y in w)
    det = n * sxx - sx * sx
    b0, b1 = (sxx * sy - sx * sxy) / det, (n * sxy - sx * sy) / det
    u, v = (sxx - 1.5 * sx) / det, (1.5 * n - sx) / det
    error = sum((q * (u + v * x)) ** 2 for q, x, _ in w) + 0.1 * (u * u + v * v)
    mean, standard_error = bandit._estimate("a", 1.5)
    assert abs(mean - b0 - 1.5 * b1) < 1e-9 and abs(standard_error - math.sqrt(error)) < 1e-9


def test_linucb_learns_and_relearns():
    assert closest_to_zero(-1, 2) == 0.0 and closest_to_zero(1, 2) == -1.0 == closest_to_zero(-3, -1)
    learned = home_regret((0.99, 1.0), "any_one", "linear", 1000, 2000)
    assert learned < 0.2 * home_regret((0.5, 0.0), "any_one", "linear", 1000, 2000)


@pytest.mark.parametrize("condition", ("random", "reset", "self_model_learn_moves", "linucb_home"))
def test_every_kind_of_condition_repeats_exactly(condition):
    assert simulate(condition, "sources", 1000, 500) == simulate(condition, "sources", 1000, 500)
