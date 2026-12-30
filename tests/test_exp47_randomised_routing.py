"""Experiment 47's rivals: with no spread they are the optimistic versions with no bonus."""
import pytest

np = pytest.importorskip("numpy")

from experiments.exp39_routing_models.routing import LinUCB  # noqa: E402
from experiments.exp41_test_first.players import StartedLearns  # noqa: E402
from experiments.exp47_randomised_routing.rivals import FAMILIES, make  # noqa: E402

PAIRS = (("linucb {} 0.998 {} 10.0", lambda: LinUCB(3, 2, 0.998, 0.0, 10.0)), ("learns {} {} 10.0 0.95", lambda: StartedLearns(3, 2, 0.0, 10.0, 0.95)))


def _choices(player, n=300):
    rng, out = np.random.default_rng(1), []
    for t in range(n):
        x = np.array([1.0, *rng.normal(size=2)])
        if t < 30:
            player.observe(x, t % 3, float(t % 3 + rng.normal()), t)
        else:
            out.append(player.choose(x, t))
            player.observe(x, out[-1], float(out[-1] + rng.normal()), t)
    return out


@pytest.mark.parametrize("style", ("own", "shared"))
@pytest.mark.parametrize("name, plain", PAIRS)
def test_no_spread_is_greedy_and_spread_explores(name, plain, style):
    greedy = _choices(plain())
    assert _choices(make(name.format(style, 0.0))(3, 2, 300)) == greedy
    wide = _choices(make(name.format(style, 30.0))(3, 2, 300))
    assert wide != greedy and len(set(wide)) == 3
    assert wide == _choices(make(name.format(style, 30.0))(3, 2, 300))


def test_every_setting_in_the_grids_can_be_built():
    for settings in FAMILIES.values():
        for s in settings:
            make(s)(3, 2, 10)


def test_worlds_and_replicates_have_their_own_draws():
    def draws(first, replicate):
        player = make("learns own 0.1 10.0 0.95", replicate)(3, 2, 10)
        player.observe(np.ones(3), 0, first, 0)
        return tuple(player.draw(3))

    assert draws(0.5, 0) == draws(0.5, 0)
    assert len({draws(y, r) for y in (0.5, 0.6) for r in (0, 1)}) == 4
