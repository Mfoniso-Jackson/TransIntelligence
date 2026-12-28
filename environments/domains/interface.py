"""What experiment 33's domains have in common: a context is shown, one
action is taken, and only that action's outcome is seen."""
from __future__ import annotations

from typing import Protocol, Sequence


class Domain(Protocol):
    name: str
    actions: Sequence[str]
    sign: float           # +1 if larger outcomes are better, -1 if smaller

    def state(self, trial: int) -> float: ...
    def expected(self, trial: int, action: str) -> float:
        """Mean outcome given everything hidden. For scoring only."""
        ...
    def step(self, trial: int, action: str) -> float:
        """Takes the action and returns its outcome. Once per trial, in order."""
        ...


def regret(domain: Domain, trial: int, action: str) -> float:
    """Expected loss against the best action; call before `step`."""
    values = {a: domain.sign * domain.expected(trial, a) for a in domain.actions}
    return max(values.values()) - values[action]
