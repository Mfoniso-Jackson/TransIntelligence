"""Experiment 34's players with a floor under their retries."""
from __future__ import annotations

from experiments.exp34_expecting_drift.players import Player
from transintelligence.meta_intelligence import (
    BoundedRechecks, DriftConfig, DriftingModelManager, SelfModelInvestigator, ShortLivedAnswers,
)


def floored(useful_for: float, budget: float | None, follow_ups: int = 20, first_look: int | None = None, **config) -> Player:
    """`budget=None` is the manager as it was."""
    def investigator(utility, n):
        inner = SelfModelInvestigator(ShortLivedAnswers(useful_for), utility, n)
        return inner if budget is None else BoundedRechecks(inner, utility, budget, follow_ups, first_look)
    return Player(models=lambda form: DriftingModelManager(form, DriftConfig(**config)), investigator=investigator)
