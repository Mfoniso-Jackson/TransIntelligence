"""`ContextForm`: linear in several numbers that describe the situation,
such as features of a question. The state is then a tuple, not one number."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ContextForm:
    size: int  # how many numbers

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("size must be positive")

    def features(self, state: Sequence[float]) -> tuple[float, ...]:
        if len(state) != self.size:
            raise ValueError(f"expected {self.size} numbers, got {len(state)}")
        return (1.0, *state)

    @property
    def n_parameters(self) -> int:
        return self.size + 1
