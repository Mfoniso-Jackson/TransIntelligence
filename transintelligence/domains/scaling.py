"""`ScalingAdapter`: puts a new domain's numbers on the scale the kernel's
settings were chosen for (docs/phase10-transfer.md).

Some settings, such as the typical size of a change, are in the units of
the outcome. Rather than choose them again for every domain, this maps
states and outcomes, linearly, so that a short warm-up looks like the
warm-up in the environment where they were chosen. It uses nothing else
about the domain."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Sequence

# Standard deviations over random actions in `ResourceControlEnv`: states
# are uniform on [-5, 5], and an action adds up to 2 either way.
REFERENCE_STATE_SD = 2.89
REFERENCE_OUTCOME_SD = 3.2


@dataclass(frozen=True)
class ScalingAdapter:
    state_mean: float
    state_scale: float
    outcome_mean: float
    outcome_scale: float

    @classmethod
    def from_warm_up(cls, states: Sequence[float], outcomes: Sequence[float]) -> "ScalingAdapter":
        if len(states) < 2 or len(states) != len(outcomes):
            raise ValueError("need at least two states, with an outcome for each")
        return cls(fmean(states), REFERENCE_STATE_SD / (pstdev(states) or REFERENCE_STATE_SD),
                   fmean(outcomes), REFERENCE_OUTCOME_SD / (pstdev(outcomes) or REFERENCE_OUTCOME_SD))

    def state(self, raw: float) -> float:
        return (raw - self.state_mean) * self.state_scale

    def outcome(self, raw: float) -> float:
        return (raw - self.outcome_mean) * self.outcome_scale
