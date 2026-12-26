"""Model lifecycle management (docs/phase8-meta-intelligence.md).

Nothing is ever deleted: replacing a model retires it, so any earlier
version can be compared against or rolled back to. Exactly one record at
a time is *serving* (status ACTIVE or DEGRADED); a DEGRADED model keeps
serving until something demonstrably better exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from transintelligence.core.common import utc_now
from transintelligence.verification import CalibrationStatus


class ModelStatus(str, Enum):
    ACTIVE = "active"
    CHALLENGER = "challenger"
    DEGRADED = "degraded"
    RETIRED = "retired"        # served, was replaced, may be recalled
    SUPERSEDED = "superseded"  # an older refit of a model that has a newer version
    REJECTED = "rejected"      # a challenger that did not earn promotion


SERVING = (ModelStatus.ACTIVE, ModelStatus.DEGRADED)

_ALLOWED = {
    ModelStatus.CHALLENGER: {ModelStatus.ACTIVE, ModelStatus.REJECTED},
    ModelStatus.ACTIVE: {ModelStatus.DEGRADED, ModelStatus.RETIRED, ModelStatus.SUPERSEDED},
    ModelStatus.DEGRADED: {ModelStatus.ACTIVE, ModelStatus.RETIRED, ModelStatus.SUPERSEDED},
    ModelStatus.RETIRED: {ModelStatus.ACTIVE},
    ModelStatus.SUPERSEDED: {ModelStatus.ACTIVE},
    ModelStatus.REJECTED: set(),
}


@dataclass(frozen=True)
class DataReference:
    """Which logged transitions a model was trained on, as inclusive
    `(first_time, last_time)` intervals into the caller's own log."""

    intervals: tuple[tuple[int, int], ...]
    n_samples: int


@dataclass(frozen=True)
class Evaluation:
    time: int
    metrics: dict[str, float]
    note: str = ""


@dataclass
class ModelRecord:
    id: str
    model: Any
    model_type: str
    version: int
    training_data: DataReference
    trained_at: int                       # logical time
    status: ModelStatus
    assumptions: tuple[str, ...] = ()
    parent_id: str | None = None
    revision_reason: str = ""
    calibration: CalibrationStatus = CalibrationStatus.INSUFFICIENT_DATA
    evaluations: list[Evaluation] = field(default_factory=list)
    registered_at: datetime = field(default_factory=utc_now)
    status_history: list[tuple[int, ModelStatus, str]] = field(default_factory=list)

    @property
    def metrics(self) -> dict[str, float]:
        """The most recent evaluation's metrics."""
        return dict(self.evaluations[-1].metrics) if self.evaluations else {}


class ModelRegistry:
    def __init__(self) -> None:
        self._records: dict[str, ModelRecord] = {}
        self._serving_id: str | None = None
        self._previous: list[str] = []  # former serving ids, most recent last

    # -- reading -------------------------------------------------------

    def get(self, model_id: str) -> ModelRecord:
        return self._records[model_id]

    def records(self, *statuses: ModelStatus) -> list[ModelRecord]:
        return [r for r in self._records.values() if not statuses or r.status in statuses]

    @property
    def serving(self) -> ModelRecord | None:
        return self._records[self._serving_id] if self._serving_id is not None else None

    def lineage(self, model_id: str) -> list[ModelRecord]:
        """The record followed by its ancestors, nearest first."""
        chain, current = [], self._records.get(model_id)
        while current is not None:
            chain.append(current)
            current = self._records.get(current.parent_id) if current.parent_id else None
        return chain

    def compare(self, a: str, b: str, metric: str) -> float | None:
        """`a`'s latest value of `metric` minus `b`'s; None if either was
        never evaluated on it."""
        va, vb = self.get(a).metrics.get(metric), self.get(b).metrics.get(metric)
        return None if va is None or vb is None else va - vb

    # -- lifecycle -----------------------------------------------------

    def register(self, model: Any, model_type: str, training_data: DataReference, time: int,
                 assumptions: tuple[str, ...] = (), parent_id: str | None = None,
                 reason: str = "") -> ModelRecord:
        """New models always start as CHALLENGER; `promote` makes one serve."""
        if parent_id is not None and parent_id not in self._records:
            raise KeyError(f"unknown parent model {parent_id!r}")
        version = self._records[parent_id].version + 1 if parent_id is not None else 1
        record = ModelRecord(f"model_{len(self._records) + 1:04d}", model, model_type, version, training_data, time,
                             ModelStatus.CHALLENGER, assumptions, parent_id, reason)
        record.status_history.append((time, ModelStatus.CHALLENGER, reason))
        self._records[record.id] = record
        return record

    def evaluate(self, model_id: str, time: int, metrics: dict[str, float], note: str = "",
                 calibration: CalibrationStatus | None = None) -> None:
        record = self.get(model_id)
        record.evaluations.append(Evaluation(time, dict(metrics), note))
        if calibration is not None:
            record.calibration = calibration

    def set_status(self, model_id: str, status: ModelStatus, time: int, reason: str = "") -> None:
        if status is ModelStatus.ACTIVE and model_id != self._serving_id:
            raise ValueError("use promote() to change which model serves")
        if status not in SERVING and model_id == self._serving_id:
            raise ValueError("the serving model can only leave service by being replaced")
        self._transition(self.get(model_id), status, time, reason)

    def promote(self, model_id: str, time: int, reason: str = "", supersede: bool = False) -> ModelRecord:
        """Makes `model_id` serve. The outgoing model is RETIRED, or
        SUPERSEDED when the new one is just a refit of it."""
        record = self.get(model_id)
        if model_id == self._serving_id:
            raise ValueError(f"{model_id} is already serving")
        if ModelStatus.ACTIVE not in _ALLOWED[record.status]:
            raise ValueError(f"a {record.status.value} model cannot be promoted")
        outgoing = self.serving
        self._transition(record, ModelStatus.ACTIVE, time, reason)
        self._serving_id = model_id
        if outgoing is not None:
            self._transition(outgoing, ModelStatus.SUPERSEDED if supersede else ModelStatus.RETIRED, time, reason)
            if not supersede:
                self._previous.append(outgoing.id)
        return record

    def rollback(self, time: int, reason: str = "", to: str | None = None) -> ModelRecord:
        """Restores a named former model, or the most recently replaced one."""
        if to is None:
            candidates = [i for i in self._previous if i != self._serving_id]
            if not candidates:
                raise ValueError("there is no earlier model to roll back to")
            to = candidates[-1]
        elif self.get(to).status not in (ModelStatus.RETIRED, ModelStatus.SUPERSEDED):
            raise ValueError(f"{to} never served, so it cannot be rolled back to")
        return self.promote(to, time, reason or "rollback")

    def _transition(self, record: ModelRecord, status: ModelStatus, time: int, reason: str) -> None:
        if status is record.status:
            return
        if status not in _ALLOWED[record.status]:
            raise ValueError(f"{record.id}: {record.status.value} -> {status.value} is not a legal transition")
        record.status = status
        record.status_history.append((time, status, reason))
