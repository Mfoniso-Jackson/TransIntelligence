"""The boundary between deciding and doing (Phase 7,
docs/phase7-agency.md).

`GuardedExecutor` is the only object that touches an environment backend,
and it calls that backend only for a request its `ActionValidator` has
approved. Irreversible actions are denied unless an explicit `approver`
says yes, so a model prediction alone can never trigger one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Hashable, Protocol

from transintelligence.prediction import Prediction


@dataclass(frozen=True)
class ActionRequest:
    action: Hashable
    state: float
    prediction: Prediction | None = None
    reversible: bool = True
    rationale: str = ""


class ActionConstraint(Protocol):
    name: str
    def violation(self, request: ActionRequest) -> str | None: ...


@dataclass(frozen=True)
class PredicateConstraint:
    """`allowed(request)` must be true for the action to run."""

    name: str
    allowed: Callable[[ActionRequest], bool]

    def violation(self, request: ActionRequest) -> str | None:
        return None if self.allowed(request) else f"constraint {self.name!r} violated"


@dataclass(frozen=True)
class ValidationResult:
    approved: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionValidator:
    allowed_actions: frozenset[Hashable] | None = None
    constraints: tuple[ActionConstraint, ...] = ()
    approver: Callable[[ActionRequest], bool] | None = None

    def validate(self, request: ActionRequest) -> ValidationResult:
        issues = []
        if self.allowed_actions is not None and request.action not in self.allowed_actions:
            issues.append(f"action {request.action!r} is not permitted")
        for constraint in self.constraints:
            issue = constraint.violation(request)
            if issue is not None:
                issues.append(issue)
        # Ask for approval only once everything else passes.
        if not issues and not request.reversible and not (self.approver is not None and self.approver(request)):
            issues.append("irreversible action has no explicit approval")
        return ValidationResult(not issues, tuple(issues))


class ExecutionStatus(str, Enum):
    EXECUTED = "executed"
    DRY_RUN = "dry_run"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass(frozen=True)
class ExecutionResult:
    request: ActionRequest
    status: ExecutionStatus
    output: Any = None
    issues: tuple[str, ...] = ()


@dataclass
class GuardedExecutor:
    """`backend(action)` performs the action, typically in a simulator."""

    backend: Callable[[Hashable], Any]
    validator: ActionValidator = field(default_factory=ActionValidator)
    dry_run: bool = False

    def validate(self, request: ActionRequest) -> ValidationResult:
        return self.validator.validate(request)

    def execute(self, request: ActionRequest) -> ExecutionResult:
        validation = self.validate(request)
        if not validation.approved:
            return ExecutionResult(request, ExecutionStatus.REJECTED, issues=validation.issues)
        if self.dry_run:
            return ExecutionResult(request, ExecutionStatus.DRY_RUN)
        try:
            return ExecutionResult(request, ExecutionStatus.EXECUTED, self.backend(request.action))
        except Exception as error:  # a backend may fail in any way; the agent must survive and record it
            return ExecutionResult(request, ExecutionStatus.FAILED, issues=(f"{type(error).__name__}: {error}",))
