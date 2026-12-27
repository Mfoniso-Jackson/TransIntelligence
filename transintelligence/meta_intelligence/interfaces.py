"""Shared vocabulary of the revision machinery
(docs/adaptive-model-governance.md)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Hashable

from transintelligence.world_models import FunctionalForm
from .diagnostics import Diagnosis
from .monitor import Assumption


class RevisionAction(str, Enum):
    RETAIN = "retain"
    UPDATE = "update"
    TRAIN_CHALLENGER = "train_challenger"
    SWITCH = "switch"
    ROLLBACK = "rollback"
    SUSPEND = "suspend"
    REQUEST_EVIDENCE = "request_evidence"


@dataclass(frozen=True)
class ModelSpec:
    """A model family the governor may fit, with what it takes for granted."""

    form: FunctionalForm
    assumptions: tuple[Assumption, ...]

    @classmethod
    def of(cls, form: FunctionalForm) -> "ModelSpec":
        common = (Assumption.STATIONARITY, Assumption.INDEPENDENCE, Assumption.GAUSSIAN_NOISE)
        return cls(form, (Assumption.LINEARITY, *common) if form is FunctionalForm.LINEAR else common)


@dataclass(frozen=True)
class GovernanceDecision:
    """One review's outcome and the evidence it rested on."""

    time: int
    action: RevisionAction
    model_id: str | None
    diagnosis: Diagnosis | None = None
    log_evidence: float | None = None  # log likelihood ratio in favour of a promoted challenger
    reason: str = ""
    overturned: frozenset[Hashable] = frozenset()  # actions an UPDATE stopped answering from pre-change data
