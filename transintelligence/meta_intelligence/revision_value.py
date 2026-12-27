"""Decides whether replacing a model is worth its price
(docs/phase8-meta-intelligence.md).

A fixed evidence threshold treats every revision alike. `RevisionValue`
asks instead what the replacement would change: how much better the
agent would act if the challenger is right, how much worse if it is
wrong, how likely each is, and for how long it would matter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Sequence

Means = Mapping[Hashable, float]  # predicted next state by action


@dataclass(frozen=True)
class RevisionValue:
    """`cost` is in units of `utility`, which scores a next state (higher
    is better). `total_steps` is how long the agent will act. The estimate
    trusts both models' means and assumes no further revision, so it
    overstates the gain from a challenger fitted to little data."""
    cost: float
    utility: Callable[[float], float]
    total_steps: int

    def __post_init__(self) -> None:
        if self.cost < 0:
            raise ValueError("cost must not be negative")

    def net(self, now: int, log_evidence: float, rivals: int, forecasts: Sequence[tuple[Means, Means]]) -> float:
        """`forecasts` pairs the incumbent's and the challenger's means at
        representative states. The challenger starts at odds of one to
        `rivals`, the number of challengers it was picked from."""
        if not forecasts:
            return -self.cost
        log_odds = log_evidence - math.log(max(rivals, 1))
        right = 1.0 / (1.0 + math.exp(-max(min(log_odds, 500.0), -500.0)))
        gain = harm = 0.0
        for incumbent, challenger in forecasts:
            keep = max(incumbent, key=lambda a: self.utility(incumbent[a]))
            replace = max(challenger, key=lambda a: self.utility(challenger[a]))
            gain += self.utility(challenger[replace]) - self.utility(challenger[keep])
            harm += self.utility(incumbent[keep]) - self.utility(incumbent[replace])
        remaining = max(self.total_steps - now, 0)
        return remaining * (right * gain - (1.0 - right) * harm) / len(forecasts) - self.cost
