"""Belief and assumption monitoring (docs/phase8-meta-intelligence.md).

A `Belief` wraps the existing epistemic `Claim` (proposition, evidence,
counter-evidence, confidence) and adds what a claim lacks: context,
validity conditions, when it was formed and every earlier confidence.
Confidence is bookkeeping about the evidence supplied, not a measurement
of truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Iterable, Sequence

from transintelligence.core.contexts import Context
from transintelligence.epistemic import Claim, Confidence, CounterEvidence, Evidence, Source
from transintelligence.verification import EvidenceVerifier, VerificationResult
from .diagnostics import structure_p_value
from .uncertainty import ResidualRecord


@dataclass(frozen=True)
class ValidityCondition:
    description: str
    holds: Callable[[dict[str, Any]], bool]


@dataclass(frozen=True)
class BeliefRevision:
    time: int
    previous_confidence: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class Belief:
    claim: Claim
    formed_at: int
    source: Source
    prior: float = 0.5
    context: Context | None = None
    validity: tuple[ValidityCondition, ...] = ()
    revisions: tuple[BeliefRevision, ...] = ()
    history: tuple[Evidence, ...] = ()  # both sides, in order of arrival

    @property
    def proposition(self) -> str:
        return self.claim.statement

    @property
    def confidence(self) -> float:
        return self.claim.confidence.value

    def violated_conditions(self, facts: dict[str, Any]) -> tuple[str, ...]:
        return tuple(c.description for c in self.validity if not c.holds(facts))


def _strength(evidence: Evidence) -> float:
    """Log-odds contribution: 0 at confidence 0.5, scaled by reliability."""
    p = min(max(evidence.confidence.value, 0.5), 0.99)
    return evidence.source.reliability * math.log(p / (1 - p))


def combine_evidence(prior: float, evidence: Iterable[Evidence], counter: Iterable[Evidence]) -> float:
    """Naive-Bayes log-odds pooling. It assumes pieces of evidence are
    independent, so evidence repeating one observation counts once per
    side: only the strongest item is kept."""
    log_odds = math.log(prior / (1 - prior))
    for sign, items in ((1.0, evidence), (-1.0, counter)):
        strongest: dict[str, float] = {}
        for item in items:
            key = item.observation_id or item.id
            strongest[key] = max(strongest.get(key, 0.0), _strength(item))
        log_odds += sign * sum(strongest.values())
    return 1.0 / (1.0 + math.exp(-max(min(log_odds, 700.0), -700.0)))


class BeliefMonitor:
    """`recent`, if given, pools only that many of a belief's latest
    pieces of evidence, so beliefs about a changing world can be
    overturned. Older evidence stays on record either way."""

    def __init__(self, recent: int | None = None) -> None:
        if recent is not None and recent < 1:
            raise ValueError("recent must be at least 1")
        self.recent = recent
        self._beliefs: dict[str, Belief] = {}

    def form(self, key: str, proposition: str, time: int, source: Source, prior: float = 0.5,
             context: Context | None = None, validity: tuple[ValidityCondition, ...] = ()) -> Belief:
        if key in self._beliefs:
            raise ValueError(f"belief {key!r} already exists; revise it instead")
        if not 0.0 < prior < 1.0:
            raise ValueError("prior must be strictly between 0 and 1")
        belief = Belief(Claim(proposition, confidence=Confidence(prior, "prior")), time, source, prior, context, validity)
        self._beliefs[key] = belief
        return belief

    def get(self, key: str) -> Belief | None:
        return self._beliefs.get(key)

    def all(self) -> dict[str, Belief]:
        return dict(self._beliefs)

    def update(self, key: str, evidence: Evidence, time: int) -> Belief:
        """Adds support, or opposition if given a `CounterEvidence`."""
        belief = self._beliefs[key]
        claim = belief.claim
        if isinstance(evidence, CounterEvidence):
            claim = replace(claim, counter_evidence=(*claim.counter_evidence, evidence))
        else:
            claim = replace(claim, evidence=(*claim.evidence, evidence))
        history = (*belief.history, evidence)
        pooled = history if self.recent is None else history[-self.recent:]
        value = combine_evidence(belief.prior, [e for e in pooled if not isinstance(e, CounterEvidence)],
                                 [e for e in pooled if isinstance(e, CounterEvidence)])
        claim = replace(claim, confidence=Confidence(value, "pooled evidence"))
        revision = BeliefRevision(time, belief.confidence, value, evidence.content)
        self._beliefs[key] = replace(belief, claim=claim, revisions=(*belief.revisions, revision), history=history)
        return self._beliefs[key]

    def verify(self, key: str) -> VerificationResult:
        """The existing `EvidenceVerifier`'s independent verdict."""
        return EvidenceVerifier().verify(self._beliefs[key].claim)

    def out_of_scope(self, facts: dict[str, Any]) -> dict[str, tuple[str, ...]]:
        """Beliefs whose validity conditions the given facts violate."""
        violated = {k: b.violated_conditions(facts) for k, b in self._beliefs.items()}
        return {k: v for k, v in violated.items() if v}


class Assumption(str, Enum):
    LINEARITY = "linearity"
    STATIONARITY = "stationarity"
    INDEPENDENCE = "independence"                    # of successive errors
    GAUSSIAN_NOISE = "gaussian_noise"
    COMPLETE_OBSERVATION = "complete_observation"    # outcomes are not missing
    CAUSAL_IDENTIFICATION = "causal_identification"


class AssumptionStatus(str, Enum):
    CONSISTENT = "consistent"      # not contradicted, which is weaker than confirmed
    VIOLATED = "violated"
    UNTESTED = "untested"          # too little data so far
    UNTESTABLE = "untestable"      # these data can never settle it


@dataclass(frozen=True)
class AssumptionCheck:
    assumption: Assumption
    status: AssumptionStatus
    statistic: float | None = None
    explanation: str = ""


def _normal_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


@dataclass(frozen=True)
class AssumptionMonitor:
    """Tests recorded assumptions against a model's scored predictions.
    Each check runs at level `alpha` on its own, so checking many models
    many times will produce some false violations."""

    alpha: float = 0.001
    min_observations: int = 60
    max_missing: float = 0.1

    def check(self, assumptions: Iterable[str], residuals: Sequence[ResidualRecord],
              expected_outcomes: int | None = None) -> tuple[AssumptionCheck, ...]:
        return tuple(self._check(Assumption(a), residuals, expected_outcomes) for a in assumptions)

    def _check(self, a: Assumption, residuals: Sequence[ResidualRecord], expected: int | None) -> AssumptionCheck:
        if a is Assumption.CAUSAL_IDENTIFICATION:
            return AssumptionCheck(a, AssumptionStatus.UNTESTABLE, explanation=(
                "unobserved confounding leaves no trace in prediction errors; it needs an intervention or a "
                "defended causal graph (see CausalGraph.satisfies_backdoor_criterion)"))
        n = len(residuals)
        if a is Assumption.COMPLETE_OBSERVATION:
            if not expected:
                return AssumptionCheck(a, AssumptionStatus.UNTESTED, explanation="expected count not supplied")
            missing = 1.0 - n / expected
            return self._verdict(a, missing > self.max_missing, missing, "fraction of outcomes missing")
        if n < self.min_observations:
            return AssumptionCheck(a, AssumptionStatus.UNTESTED, explanation=f"only {n} scored predictions")
        z = [r.z for r in residuals]
        mean = sum(z) / n
        var = max(sum((v - mean) ** 2 for v in z) / n, 1e-12)
        if a is Assumption.LINEARITY:
            p = structure_p_value(residuals)
            return self._verdict(a, p < self.alpha, p, "p-value for leftover dependence on the state")
        if a is Assumption.STATIONARITY:
            # The two halves should have equal mean square error.
            half = n // 2
            sq = [v * v for v in z]
            first, second = sq[:half], sq[half:]
            m1, m2 = sum(first) / half, sum(second) / (n - half)
            v1 = sum((v - m1) ** 2 for v in first) / half
            v2 = sum((v - m2) ** 2 for v in second) / (n - half)
            p = _normal_two_sided((m2 - m1) / math.sqrt(max(v1 / half + v2 / (n - half), 1e-12)))
            return self._verdict(a, p < self.alpha, p, "p-value for equal error size in both halves")
        if a is Assumption.INDEPENDENCE:
            r1 = sum((z[i] - mean) * (z[i + 1] - mean) for i in range(n - 1)) / (n * var)
            return self._verdict(a, _normal_two_sided(r1 * math.sqrt(n)) < self.alpha, r1, "lag-1 autocorrelation")
        skew = sum((v - mean) ** 3 for v in z) / n / var ** 1.5
        kurtosis = sum((v - mean) ** 4 for v in z) / n / var ** 2 - 3.0
        jarque_bera = n / 6.0 * (skew ** 2 + kurtosis ** 2 / 4.0)
        return self._verdict(a, math.exp(-jarque_bera / 2.0) < self.alpha, jarque_bera, "Jarque-Bera statistic")

    @staticmethod
    def _verdict(a: Assumption, violated: bool, statistic: float, explanation: str) -> AssumptionCheck:
        status = AssumptionStatus.VIOLATED if violated else AssumptionStatus.CONSISTENT
        return AssumptionCheck(a, status, statistic, explanation)
