"""Phase 8: registry, beliefs, assumptions, uncertainty, diagnostics,
investigation and the governor."""
import math
import random

import pytest

from environments.transworld import NUDGES, RegimeSchedule, ScheduledRegimeEnv
from transintelligence.agents import AdaptiveAgent, GuardedExecutor
from transintelligence.core.events import EventStore
from transintelligence.core.observations import Observation
from transintelligence.epistemic import Confidence, CounterEvidence, Evidence, Source
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, Assumption, AssumptionMonitor, AssumptionStatus, BeliefMonitor, DataReference,
    ErrorPattern, GovernorConfig, InvestigationKind, InvestigationOption, ModelDiagnostics, ModelRegistry, ModelSpec,
    ModelStatus, PeriodicInvestigator, ResidualRecord, RevisionAction, UncertaintyInvestigator, ValidityCondition,
    ValueOfInformationInvestigator, assess_uncertainty, choose_investigation, consistent_error_p_value,
    estimate_onset, expected_value_of_probing,
)
from transintelligence.prediction import Prediction, Transition
from transintelligence.verification import CalibrationStatus, VerificationStatus
from transintelligence.world_models import FunctionalForm

ACTIONS = tuple(NUDGES)
DATA = DataReference(((0, 10),), 11)


# -- registry ---------------------------------------------------------------

def registry_with(n):
    registry = ModelRegistry()
    records = [registry.register(object(), "linear", DATA, i) for i in range(n)]
    registry.promote(records[0].id, 0)
    return registry, records


def test_registration_versions_and_lineage():
    registry = ModelRegistry()
    a = registry.register("m1", "linear", DATA, 5, ("linearity",), reason="first")
    b = registry.register("m2", "linear", DATA, 9, parent_id=a.id, reason="more data")
    assert (a.version, b.version) == (1, 2)
    assert a.status is ModelStatus.CHALLENGER and registry.serving is None
    assert [r.id for r in registry.lineage(b.id)] == [b.id, a.id]
    assert (b.revision_reason, b.trained_at, b.training_data) == ("more data", 9, DATA)
    with pytest.raises(KeyError):
        registry.register("m3", "linear", DATA, 9, parent_id="nope")


def test_promotion_retires_but_never_deletes():
    registry, (a, b) = registry_with(2)
    registry.promote(b.id, 3, "better")
    assert registry.serving is b and a.status is ModelStatus.RETIRED
    assert registry.get(a.id).model is a.model
    assert [s for _, s, _ in a.status_history] == [ModelStatus.CHALLENGER, ModelStatus.ACTIVE, ModelStatus.RETIRED]


def test_rollback_defaults_to_the_last_replaced_model_and_accepts_a_name():
    registry, (a, b, c) = registry_with(3)
    registry.promote(b.id, 1)
    registry.promote(c.id, 2)
    assert registry.rollback(3) is b
    assert c.status is ModelStatus.RETIRED
    assert registry.rollback(4, to=a.id) is a


def test_illegal_lifecycle_moves_are_refused():
    registry, (a, b) = registry_with(2)
    with pytest.raises(ValueError):
        registry.rollback(1)  # nothing earlier
    with pytest.raises(ValueError):
        registry.rollback(1, to=b.id)  # never served
    with pytest.raises(ValueError):
        registry.set_status(a.id, ModelStatus.RETIRED, 1)  # would leave nothing serving
    registry.set_status(b.id, ModelStatus.REJECTED, 1)
    with pytest.raises(ValueError):
        registry.promote(b.id, 2)


def test_degraded_model_keeps_serving():
    registry, (a,) = registry_with(1)
    registry.set_status(a.id, ModelStatus.DEGRADED, 1)
    assert registry.serving is a


def test_comparison_uses_latest_evaluations():
    registry, (a, b) = registry_with(2)
    assert registry.compare(a.id, b.id, "rmse") is None
    registry.evaluate(a.id, 1, {"rmse": 0.9})
    registry.evaluate(a.id, 2, {"rmse": 0.5}, calibration=CalibrationStatus.WELL_CALIBRATED)
    registry.evaluate(b.id, 2, {"rmse": 0.3})
    assert registry.compare(a.id, b.id, "rmse") == pytest.approx(0.2)
    assert len(a.evaluations) == 2 and a.calibration is CalibrationStatus.WELL_CALIBRATED


# -- beliefs ----------------------------------------------------------------

SENSOR = Source("sensor", reliability=0.9)


def evidence(confidence=0.9, observation_id=None, cls=Evidence):
    return cls("reading", SENSOR, observation_id, Confidence(confidence))


def test_belief_updates_track_support_opposition_and_history():
    beliefs = BeliefMonitor()
    beliefs.form("b", "the pump drives the tank", 0, SENSOR)
    up = beliefs.update("b", evidence(), 1).confidence
    down = beliefs.update("b", evidence(0.95, cls=CounterEvidence), 2)
    assert up > 0.8 > 0.5 > down.confidence
    assert [r.time for r in down.revisions] == [1, 2]
    assert down.revisions[1].previous_confidence == up
    assert beliefs.verify("b").status is VerificationStatus.CONTRADICTED


def test_repeating_one_observation_does_not_raise_confidence():
    beliefs = BeliefMonitor()
    beliefs.form("b", "x", 0, SENSOR)
    once = beliefs.update("b", evidence(observation_id="obs1"), 1).confidence
    assert beliefs.update("b", evidence(observation_id="obs1"), 2).confidence == once
    assert beliefs.update("b", evidence(observation_id="obs2"), 3).confidence > once


def test_evenly_conflicting_evidence_returns_to_the_prior():
    beliefs = BeliefMonitor()
    beliefs.form("b", "x", 0, SENSOR, prior=0.3)
    beliefs.update("b", evidence(), 1)
    assert beliefs.update("b", evidence(cls=CounterEvidence), 1).confidence == pytest.approx(0.3)


def test_validity_conditions_flag_out_of_scope_beliefs():
    beliefs = BeliefMonitor()
    beliefs.form("b", "x", 0, SENSOR, validity=(ValidityCondition("cold only", lambda f: f["temp"] < 10),))
    assert beliefs.out_of_scope({"temp": 5}) == {}
    assert beliefs.out_of_scope({"temp": 50}) == {"b": ("cold only",)}


def test_a_belief_is_revised_not_silently_overwritten():
    beliefs = BeliefMonitor()
    beliefs.form("b", "x", 0, SENSOR)
    with pytest.raises(ValueError):
        beliefs.form("b", "y", 1, SENSOR)


# -- assumptions, uncertainty, diagnostics -----------------------------------

def residuals(values, seed=0, sigma=1.0):
    rng = random.Random(seed)
    return [ResidualRecord(i, rng.uniform(-5, 5), rng.choice(ACTIONS), v * sigma, v) for i, v in enumerate(values)]


def gauss(n, seed=1, sigma=1.0):
    rng = random.Random(seed)
    return [rng.gauss(0, sigma) for _ in range(n)]


def verdict(assumption, records, **kwargs):
    return AssumptionMonitor().check([assumption], records, **kwargs)[0].status


def test_assumptions_hold_on_clean_errors():
    records = residuals(gauss(300))
    for a in (Assumption.LINEARITY, Assumption.STATIONARITY, Assumption.INDEPENDENCE, Assumption.GAUSSIAN_NOISE):
        assert verdict(a, records) is AssumptionStatus.CONSISTENT


def test_each_assumption_violation_is_caught():
    noise = gauss(300)
    curved = [ResidualRecord(r.time, r.state, r.action, r.z + 0.1 * r.state * abs(r.state), r.z) for r in residuals(noise)]
    assert verdict(Assumption.LINEARITY, curved) is AssumptionStatus.VIOLATED
    assert verdict(Assumption.STATIONARITY, residuals(noise[:150] + gauss(150, 2, 4.0))) is AssumptionStatus.VIOLATED
    walk = [0.0]
    for v in noise:
        walk.append(0.8 * walk[-1] + v)
    assert verdict(Assumption.INDEPENDENCE, residuals(walk)) is AssumptionStatus.VIOLATED
    assert verdict(Assumption.GAUSSIAN_NOISE, residuals([v ** 3 for v in noise])) is AssumptionStatus.VIOLATED
    assert verdict(Assumption.COMPLETE_OBSERVATION, residuals(noise), expected_outcomes=600) is AssumptionStatus.VIOLATED


def test_untested_and_untestable_are_not_reported_as_consistent():
    assert verdict(Assumption.LINEARITY, residuals(gauss(10))) is AssumptionStatus.UNTESTED
    assert verdict(Assumption.CAUSAL_IDENTIFICATION, residuals(gauss(300))) is AssumptionStatus.UNTESTABLE


def test_uncertainty_report_keeps_its_parts_separate():
    predictions = [Prediction("a", 0.0, 1.0, 0.5)] * 50
    honest = assess_uncertainty(residuals(gauss(50)), predictions)
    assert (honest.aleatoric_sigma, honest.epistemic_sigma) == (1.0, 0.5)
    assert not honest.overconfident and honest.sufficient_evidence
    assert assess_uncertainty(residuals(gauss(50, sigma=4.0))).overconfident
    assert not assess_uncertainty(residuals(gauss(50, sigma=0.1))).overconfident  # underconfident instead
    assert not assess_uncertainty(residuals([1.0])).sufficient_evidence


def pattern(values):
    return ModelDiagnostics().diagnose(residuals(values)).pattern


def test_diagnosis_separates_kinds_of_error():
    quiet = gauss(150)
    assert pattern(quiet) is ErrorPattern.HEALTHY
    assert pattern(quiet[:10]) is ErrorPattern.INSUFFICIENT_DATA
    assert pattern(quiet[:70] + [6.0] + quiet[70:]) is ErrorPattern.RANDOM_ERROR
    assert pattern(quiet + gauss(40, 2, 8.0)) is ErrorPattern.ABRUPT_CHANGE
    assert pattern(quiet + [v * i / 10 for i, v in enumerate(gauss(100, 3))]) is ErrorPattern.GRADUAL_DEGRADATION
    assert pattern(quiet + gauss(30, 2, 8.0) + gauss(12, 4)) is ErrorPattern.TRANSIENT_NOISE


def test_misspecification_is_not_mistaken_for_change():
    records = [ResidualRecord(r.time, r.state, r.action, r.z + 0.15 * r.state * abs(r.state), r.z + 0.15 * r.state * abs(r.state))
               for r in residuals(gauss(200))]
    assert ModelDiagnostics().diagnose(records).pattern is ErrorPattern.MISSPECIFICATION


def test_calibration_alarm_catches_a_change_whose_mean_is_zero():
    values = gauss(60) + [4.0 * (-1) ** i for i in range(20)]
    assert ModelDiagnostics(use_cusum=False).alarms(residuals(values))
    assert not ModelDiagnostics(use_calibration=False).alarms(residuals(values))


def test_onset_estimate_is_close():
    assert abs(estimate_onset(gauss(100) + gauss(40, 2, 6.0)) - 100) <= 5


# -- investigation ----------------------------------------------------------

def loss(x):
    return -x * x


def test_investigation_stops_when_nothing_is_worth_its_cost():
    cheap = InvestigationOption(InvestigationKind.RUN_SIMULATION, "simulate", 1.0, 0.2)
    human = InvestigationOption(InvestigationKind.ASK_HUMAN, "ask", 5.0, 2.0)
    useless = InvestigationOption(InvestigationKind.GATHER_OBSERVATION, "look", 0.0, 0.1)
    assert choose_investigation([cheap, human, useless]) is human
    assert choose_investigation([cheap, human, useless], budget=1.0) is cheap
    assert choose_investigation([useless]) is None


def test_probing_is_worthless_when_no_answer_would_change_the_choice():
    clear = expected_value_of_probing({"a": 0.0, "b": 5.0}, {"a": 0.01, "b": 0.01}, "b", 0.09, 5, loss)
    close = expected_value_of_probing({"a": 0.5, "b": 0.6}, {"a": 0.01, "b": 1.0}, "b", 0.09, 5, loss)
    assert clear < 1e-9 and close > 0.01
    assert expected_value_of_probing({"a": 0.5, "b": 0.6}, {"a": 0.0, "b": 0.0}, "b", 0.09, 5, loss) == 0.0


def test_value_of_probing_grows_with_samples():
    values = [expected_value_of_probing({"a": 0.5, "b": 0.6}, {"a": 0.01, "b": 1.0}, "b", 0.5, n, loss) for n in (1, 5, 50)]
    assert values == sorted(values) and values[0] < values[-1]


class FixedModels:
    def known_actions(self): return {"a", "b"}
    def predict(self, state, action): return Prediction(action, {"a": 0.5, "b": 0.7}[action], 0.3, 0.05)


def test_voi_investigator_responds_to_cost_staleness_and_horizon():
    def proposals(cost, total=1000, hazard=0.01, start=0):
        investigator = ValueOfInformationInvestigator(cost, loss, hazard, 1.0, total)
        return investigator.propose(1.0, FixedModels(), ("a", "b"), start)
    assert proposals(0.01, start=200) is not None
    assert proposals(1e6, start=200) is None
    assert proposals(0.01, total=200, start=200) is None        # no decisions left to improve
    assert proposals(0.5, hazard=0.0, start=200) is None        # nothing can have changed


def test_a_surprise_raises_doubt_about_every_action_but_agreement_only_about_one():
    investigator = UncertaintyInvestigator(0.5, 0.005, 1.0)
    p = Prediction("a", 0.0, 0.3)
    investigator.observe(p, Transition(0.0, "a", 0.1, 100))
    investigator.observe(p, Transition(0.0, "b", 0.1, 100))
    assert investigator.change_probability("a", 100) < 0.2
    investigator.observe(p, Transition(0.0, "a", 3.0, 101))
    assert investigator.change_probability("b", 101) > 0.9
    investigator.observe(p, Transition(0.0, "a", 0.0, 102))
    assert investigator.change_probability("b", 102) > 0.9


def test_a_revision_clears_doubt_only_for_actions_the_new_model_learned():
    """Regression: doubt used to stay at 1 after the first change, so
    every action looked worth probing for ever."""
    class HalfTrained:
        def known_actions(self): return {"a", "b"}
        def predict(self, state, action): return Prediction(action, 0.0, 0.3, inherited=action == "b")

    investigator = UncertaintyInvestigator(0.5, 0.001, 1.0)
    investigator.observe(Prediction("a", 0.0, 0.3), Transition(0.0, "a", 3.0, 10))
    assert investigator.change_probability("b", 10) > 0.9   # never probed, but doubted too
    investigator.revised(HalfTrained(), ("a", "b"), 10)
    assert investigator.change_probability("a", 11) < 0.01
    assert investigator.change_probability("b", 11) > 0.9
    # An ancestor's miss is no evidence against what the new model learned.
    investigator.observe(Prediction("b", 0.0, 0.3, inherited=True), Transition(0.0, "b", 3.0, 12))
    assert investigator.change_probability("a", 12) < 0.01
    # Learning "b" at last clears it as well.
    investigator.variance(Prediction("b", 3.0, 0.3), 13)
    assert investigator.change_probability("b", 13) == 0.0


def test_no_investigation_before_there_is_a_model():
    class Empty:
        def known_actions(self): return set()
    assert PeriodicInvestigator(1).propose(0.0, Empty(), ACTIONS, 0) is None


# -- governor ---------------------------------------------------------------

def drive(governor, scale, trials, seed=0, gamma=0.0, multiplier=lambda t: 1.0):
    """Random actions, so behaviour here does not depend on a policy."""
    env = ScheduledRegimeEnv(RegimeSchedule("test", scale, noise_multiplier=multiplier), trials, seed, gamma)
    rng = random.Random(seed)
    for t in range(trials):
        a = rng.choice(ACTIONS)
        governor.observe(Transition(env.states[t], a, env.outcome(t, a), t))
    return governor


def revisions(governor):
    return [d for d in governor.decisions if d.action in (RevisionAction.SWITCH, RevisionAction.ROLLBACK)]


def test_insufficient_evidence_requests_more_and_predicts_nothing():
    governor = drive(AdaptiveModelGovernor(), lambda t: 1.0, 20)
    assert governor.decisions[-1].action is RevisionAction.REQUEST_EVIDENCE
    assert governor.predict(0.0, "tiny_up") is None and not governor.reliable()


def test_stationary_noise_rarely_causes_a_revision():
    counts = [len(revisions(drive(AdaptiveModelGovernor(), lambda t: 1.0, 800, seed))) for seed in range(8)]
    assert sum(counts) <= 1


def test_a_noise_burst_rarely_replaces_the_model():
    burst = lambda t: 6.0 if 300 <= t < 330 else 1.0
    counts = [len(revisions(drive(AdaptiveModelGovernor(), lambda t: 1.0, 600, seed, multiplier=burst))) for seed in range(8)]
    # Not never: a severe burst can still cause a wrong switch now and then.
    assert sum(c > 0 for c in counts) <= 1


def test_change_opens_a_challenge_then_switches_and_keeps_the_old_model():
    governor = drive(AdaptiveModelGovernor(), lambda t: 1.0 if t < 300 else -1.0, 500)
    switch = revisions(governor)[0]
    assert 300 < switch.time < 380 and switch.log_evidence > math.log(100)
    assert governor.predict(0.0, "large_up").mean == pytest.approx(-2.0, abs=0.3)
    retired = governor.registry.records(ModelStatus.RETIRED)
    assert retired[0].model.predict(0.0, "large_up") == pytest.approx(2.0, abs=0.3)


def test_returning_regimes_recall_the_old_model():
    governor = drive(AdaptiveModelGovernor(), lambda t: 1.0 if (t // 300) % 2 == 0 else -1.0, 1200)
    kinds = [d.action for d in revisions(governor)]
    assert kinds[0] is RevisionAction.SWITCH
    assert kinds.count(RevisionAction.ROLLBACK) >= 2


def test_recall_can_be_disabled():
    governor = drive(AdaptiveModelGovernor(config=GovernorConfig(recall_retired=False)),
                     lambda t: 1.0 if (t // 300) % 2 == 0 else -1.0, 900)
    assert {d.action for d in revisions(governor)} == {RevisionAction.SWITCH}


def test_misspecified_model_is_replaced_by_the_right_form():
    specs = [ModelSpec.of(FunctionalForm.LINEAR), ModelSpec.of(FunctionalForm.SIGNED_QUADRATIC)]
    governor = drive(AdaptiveModelGovernor(specs), lambda t: 1.0, 800, gamma=0.3)
    assert governor.registry.serving.model_type == "signed_quadratic"


def test_grossly_wrong_predictions_are_suspended_until_resolved():
    governor = AdaptiveModelGovernor()
    env = ScheduledRegimeEnv(RegimeSchedule("s", lambda t: 1.0 if t < 300 else -1.0), 500, 0)
    rng, reliable = random.Random(0), []
    for t in range(500):
        a = rng.choice(ACTIONS)
        governor.observe(Transition(env.states[t], a, env.outcome(t, a), t))
        reliable.append(governor.reliable())
    assert all(reliable[60:300]) and not all(reliable[300:400]) and reliable[-1]


def scored(pairs):
    return [ResidualRecord(i, 0.0, a, z, z) for i, (a, z) in enumerate(pairs)]


def test_consistent_errors_are_told_apart_from_loud_noise():
    changed = scored([("a", 8.0), ("b", -9.0), ("a", 7.0), ("b", -8.0), ("a", 9.0), ("b", -7.0), ("a", 8.0)])
    assert consistent_error_p_value(changed) < 0.05
    rng = random.Random(0)
    false = [consistent_error_p_value(scored([(rng.choice("abc"), rng.gauss(0, 50.0)) for _ in range(10)])) < 0.05
             for _ in range(400)]
    assert sum(false) / 400 < 0.08                                      # its level, however loud the noise


def test_consistency_needs_repeated_actions():
    assert consistent_error_p_value([]) == 1.0
    assert consistent_error_p_value(scored([("a", 50.0), ("b", -50.0), ("c", 50.0)])) == 1.0
    many = scored([("a", 5.0)] * 30)
    assert consistent_error_p_value(many) == consistent_error_p_value(many) < 0.01


def test_noise_aware_suspension_ignores_a_burst_but_not_a_change():
    def suspended(schedule, alpha):
        count = 0
        for seed in range(6):
            governor = AdaptiveModelGovernor(config=GovernorConfig(suspend_alpha=alpha))
            env = ScheduledRegimeEnv(schedule, 500, seed)
            rng = random.Random(seed)
            for t in range(500):
                a = rng.choice(ACTIONS)
                governor.observe(Transition(env.states[t], a, env.outcome(t, a), t))
                count += governor.suspended
        return count
    burst = RegimeSchedule("b", lambda t: 1.0, noise_multiplier=lambda t: 6.0 if 300 <= t < 340 else 1.0)
    change = RegimeSchedule("c", lambda t: 1.0 if t < 300 else -1.0)
    assert suspended(burst, 0.05) < 0.5 * suspended(burst, None)
    assert suspended(change, 0.05) > 0.5 * suspended(change, None) > 0


def test_a_model_that_never_saw_an_action_inherits_from_its_ancestor():
    governor = AdaptiveModelGovernor()
    env = ScheduledRegimeEnv(RegimeSchedule("s", lambda t: 1.0 if t < 300 else -1.0), 420, 0)
    rng = random.Random(0)
    for t in range(420):
        a = rng.choice(ACTIONS if t < 300 else ("large_up", "large_down"))
        governor.observe(Transition(env.states[t], a, env.outcome(t, a), t))
    assert revisions(governor)
    assert not governor.predict(0.0, "large_up").inherited
    assert governor.predict(0.0, "tiny_up").inherited
    assert governor.known_actions() == set(ACTIONS)


def test_governor_reports_its_uncertainty_and_assumptions():
    governor = drive(AdaptiveModelGovernor(), lambda t: 1.0, 400)
    report = governor.uncertainty()
    assert report.aleatoric_sigma == pytest.approx(0.3, abs=0.05) and report.epistemic_sigma < 0.1
    assert {c.assumption for c in governor.check_assumptions()} >= {Assumption.LINEARITY, Assumption.STATIONARITY}


def test_late_feedback_is_filed_by_decision_time():
    governor = AdaptiveModelGovernor()
    for t in (5, 2, 9, 2):
        governor.observe(Transition(0.0, "tiny_up", 0.3, t))
    assert [t.time for t in governor._log] == [2, 2, 5, 9]


def test_adaptive_agent_runs_a_governor_unchanged_and_logs_its_revisions():
    env = ScheduledRegimeEnv(RegimeSchedule("s", lambda t: 1.0 if t < 300 else -1.0), 600, 0)
    events, clock = EventStore(), iter(range(600))
    agent = AdaptiveAgent(actions=ACTIONS, encoder=lambda s: s.values["tank.level"], score_fn=loss,
                          models=AdaptiveModelGovernor(), executor=GuardedExecutor(lambda a: env.outcome(next(clock), a)),
                          events=events, rng=random.Random(0))
    regret = []
    for t in range(600):
        cycle = agent.step([Observation("tank", "level", env.states[t], "sensor")])
        regret.append(env.regret(t, cycle.decision.action))
        agent.receive_feedback(cycle.decision.id, cycle.execution.output)
    assert "model_revision" in [e.event_type for e in events.sequence_for("adaptive_agent")]
    assert sum(regret[-100:]) / 100 < 0.2


def test_a_recency_window_lets_an_entrenched_belief_be_overturned():
    entrenched, adaptive = BeliefMonitor(), BeliefMonitor(recent=2)
    for beliefs in (entrenched, adaptive):
        beliefs.form("b", "x", 0, SENSOR)
        for t in range(10):
            beliefs.update("b", evidence(), t)
        for t in range(10, 12):
            beliefs.update("b", evidence(cls=CounterEvidence), t)
    assert entrenched.get("b").confidence > 0.9 and adaptive.get("b").confidence < 0.1
    assert len(adaptive.get("b").claim.evidence) == 10  # nothing forgotten
