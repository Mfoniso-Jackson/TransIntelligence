"""What plays in experiment 34, and the one loop they all play in."""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Hashable

from environments.domains import DOMAINS
from environments.domains.generated import KINDS, GeneratedDomain
from environments.domains.interface import regret as domain_regret
from environments.transworld import LongLivedEnv
from experiments.exp21_adaptive_model_revision.baselines import HardResetManager
from experiments.exp21_adaptive_model_revision.run import GAMMAS, form_for
from experiments.exp29_long_lived_self_model.run import ACTIONS, PATTERNS, SHIFT, WARMUP
from experiments.exp30_per_action_governor.run import EVIDENCE
from experiments.exp33_transfer.linucb import DiscountedLinUCB, closest_to_zero
from transintelligence.agents import RefittingModelManager
from transintelligence.domains.scaling import ScalingAdapter
from transintelligence.meta_intelligence import (
    DriftConfig, DriftingModelManager, LearnedSelfModel, PerActionConfig, PerActionGovernor,
    RecordKeepingInvestigator, SelfModelInvestigator, ShortLivedAnswers,
)
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm


# -- places ------------------------------------------------------------

class Home:
    """Experiment 29's long-lived worlds, seen as a domain."""

    scaled = False

    def __init__(self, pattern: str, environment: str, n_trials: int, seed: int) -> None:
        gamma = GAMMAS[environment]
        self.env, self.actions, self.form = LongLivedEnv(PATTERNS[pattern], n_trials, seed, gamma), ACTIONS, form_for(gamma)
        self.regret, self.step = self.env.regret, self.env.outcome

    def state(self, trial: int) -> float:
        return self.env.states[trial]

    def utility(self, y: float) -> float:
        return -y * y

    best_within = staticmethod(closest_to_zero)


class Away:
    """Any domain with its own units; models see it through `ScalingAdapter`."""

    scaled, form = True, FunctionalForm.LINEAR

    def __init__(self, domain) -> None:
        self.domain, self.actions, self.state, self.step, self._sign = domain, domain.actions, domain.state, domain.step, domain.sign

    def regret(self, trial: int, action: Hashable) -> float:
        return domain_regret(self.domain, trial, action)

    def utility(self, y: float) -> float:
        return self._sign * y

    def best_within(self, low: float, high: float) -> float:
        return max(self.utility(low), self.utility(high))


def place(name: str, n_trials: int, seed: int):
    if name.startswith("home/"):
        return Home(*name.split("/")[1:], n_trials, seed)
    return Away(DOMAINS[name](n_trials, seed) if name in DOMAINS else GeneratedDomain(name, n_trials, seed))


# -- players -----------------------------------------------------------

class SlidingWindowLinUCB(DiscountedLinUCB):
    """The other published way to forget: only the last `window` trials
    count (Cheung, Simchi-Levi and Zhu, 2019)."""

    def __init__(self, actions, window: int, bonus: float) -> None:
        super().__init__(actions, 1.0, bonus)
        self.window, self._kept = window, deque()

    def observe(self, x, action, y) -> None:
        squared = (y - self._estimate(action, x)[0]) ** 2
        super().observe(x, action, y)
        row = (1.0, x, x * x, y, x * y, 1.0, x, x * x)
        self._kept.append((action, row, squared))
        if len(self._kept) > self.window:
            action, row, squared = self._kept.popleft()
            self.sums[action] = [s - r for s, r in zip(self.sums[action], row)]
            self.squares, self.weight = max(self.squares - squared, 1e-9), self.weight - 1.0


@dataclass(frozen=True)
class Player:
    """A bandit, or a model manager with or without an investigator.
    With neither it acts at random."""

    bandit: Callable | None = None                      # actions -> bandit
    models: Callable | None = None                      # form -> manager
    investigator: Callable | None = field(default=None)  # (utility, n_trials) -> investigator


def discounted(discount: float, bonus: float) -> Player:
    return Player(bandit=lambda actions: DiscountedLinUCB(actions, discount, bonus))


def windowed(window: int, bonus: float) -> Player:
    return Player(bandit=lambda actions: SlidingWindowLinUCB(actions, window, bonus))


def drifting(useful_for: float | None, least_doubt: float = 0.0, **config) -> Player:
    """`least_doubt` came with experiment 35; without it this is experiment 34's method."""
    return Player(models=lambda form: DriftingModelManager(form, DriftConfig(least_doubt=least_doubt, **config)),
                  investigator=useful_for and (lambda utility, n: SelfModelInvestigator(ShortLivedAnswers(useful_for), utility, n)))


def _per_action(form):
    return PerActionGovernor(form, PerActionConfig(evidence=EVIDENCE))


NEVER_ADAPTS = Player(models=lambda form: RefittingModelManager(form))
RESET = Player(models=lambda form: HardResetManager(form, burn_in=200, settle=40))
PER_ACTION = Player(models=_per_action)
SELF_MODEL = Player(models=_per_action,
                    investigator=lambda utility, n: RecordKeepingInvestigator(LearnedSelfModel(SHIFT, 100), utility, n))


# -- the loop ----------------------------------------------------------

def play(player: Player, where, seed: int, n_trials: int) -> dict[str, float]:
    """`where` is a name that `place` knows, or a place."""
    here = place(where, n_trials, seed) if isinstance(where, str) else where
    actions, utility = here.actions, here.utility
    bandit = player.bandit(actions) if player.bandit else None
    models = player.models(here.form) if player.models else None
    investigator = player.investigator(utility, n_trials) if player.investigator else None
    rng = random.Random(f"{seed}/policy")
    result = dict.fromkeys(("regret", "retries", "revisions"), 0.0)
    adapter, held = None, []

    def learn(x: float, action: Hashable, y: float, trial: int) -> None:
        if bandit is not None:
            bandit.observe(x, action, y)
        if models is None:
            return
        update = models.observe(Transition(x, action, y, trial))
        if update is not None and update.changed:
            result["revisions"] += 1
            if investigator is not None:
                investigator.revised(models, actions, trial)

    def decide(x: float, trial: int) -> Hashable:
        if trial < WARMUP or bandit is None and models is None:
            return rng.choice(actions)
        if bandit is not None:
            return bandit.choose(x, here.best_within)
        if not models.reliable() or len(models.known_actions()) < len(actions):
            return rng.choice(actions)
        probe = investigator.propose(x, models, actions, trial) if investigator is not None else None
        if probe is not None:
            result["retries"] += 1
            return probe.action
        return max(actions, key=lambda a: utility(models.predict(x, a).mean))

    for trial in range(n_trials):
        x = here.state(trial)
        if here.scaled and trial == WARMUP:
            adapter = ScalingAdapter.from_warm_up([s for s, _, _ in held], [y for _, _, y in held])
            for t, (s, a, y) in enumerate(held):
                learn(adapter.state(s), a, adapter.outcome(y), t)
        if adapter is not None:
            x = adapter.state(x)
        action = decide(x, trial)
        if trial >= WARMUP:
            result["regret"] += here.regret(trial, action)
        y = here.step(trial, action)
        if not here.scaled:
            learn(x, action, y, trial)
        elif adapter is None:
            held.append((x, action, y))
        else:
            learn(x, action, adapter.outcome(y), trial)
    if isinstance(models, DriftingModelManager):
        result["rate"] = models.shared_rate()
    return result


HOME = tuple(f"home/{p}/{e}" for e in GAMMAS for p in PATTERNS)
DEVELOPMENT = (*DOMAINS, "home/all/linear", "home/all/nonlinear")
HELD_OUT = KINDS
