"""Phase 8: monitoring, diagnosing and revising the system's own models."""
from .controller import AdaptiveModelGovernor, AnswerSource, GovernorConfig, action_counts
from .diagnostics import Diagnosis, ErrorPattern, ModelDiagnostics, consistent_error_p_value, estimate_onset, structure_p_value
from .drift import DriftConfig, DriftingModelManager, ShortLivedAnswers
from .interfaces import GovernanceDecision, ModelSpec, RevisionAction
from .investigation import (
    InvestigationKind, InvestigationOption, PeriodicInvestigator, RandomInvestigator, UncertaintyInvestigator,
    ValueOfInformationInvestigator, choose_investigation, expected_value_of_probing,
)
from .learned_change import LearningInvestigator
from .local_revision import still_valid
from .model_registry import DataReference, Evaluation, ModelRecord, ModelRegistry, ModelStatus
from .monitor import (
    Assumption, AssumptionCheck, AssumptionMonitor, AssumptionStatus, Belief, BeliefMonitor, BeliefRevision,
    ValidityCondition, combine_evidence,
)
from .planned_investigation import PlannedInvestigator, PredictedWorth
from .per_action import PerActionConfig, PerActionGovernor
from .revision_value import RevisionValue
from .rechecks import BoundedRechecks
from .self_model import RecheckInvestigator, SelfAssessment, SelfModel, SelfModelInvestigator
from .self_record import LearnedSelfModel, RecordKeepingInvestigator
from .uncertainty import ResidualRecord, UncertaintyReport, assess_uncertainty

__all__ = [
    "AdaptiveModelGovernor", "AnswerSource", "GovernorConfig", "action_counts",
    "Diagnosis", "ErrorPattern", "ModelDiagnostics", "consistent_error_p_value", "estimate_onset", "structure_p_value",
    "GovernanceDecision", "ModelSpec", "RevisionAction",
    "InvestigationKind", "InvestigationOption", "PeriodicInvestigator", "RandomInvestigator",
    "UncertaintyInvestigator", "LearningInvestigator", "ValueOfInformationInvestigator", "choose_investigation", "expected_value_of_probing",
    "DataReference", "Evaluation", "ModelRecord", "ModelRegistry", "ModelStatus",
    "Assumption", "AssumptionCheck", "AssumptionMonitor", "AssumptionStatus", "Belief", "BeliefMonitor",
    "BeliefRevision", "ValidityCondition", "combine_evidence",
    "DriftConfig", "DriftingModelManager", "ShortLivedAnswers", "BoundedRechecks",
    "PlannedInvestigator", "PredictedWorth",
    "PerActionConfig", "PerActionGovernor", "RevisionValue", "still_valid", "RecheckInvestigator", "SelfAssessment",
    "SelfModel", "LearnedSelfModel", "RecordKeepingInvestigator", "SelfModelInvestigator",
    "ResidualRecord", "UncertaintyReport", "assess_uncertainty",
]
