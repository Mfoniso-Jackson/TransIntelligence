"""Experiment 21 -- can evidence-driven governance of competing models
beat never adapting, a sliding window, a hard reset and a plain parallel
challenger? (docs/adaptive-model-governance.md)

Hypotheses, fixed before running on the evaluation seeds:

H1 (RQ1). Keeping the incumbent while challengers are tested gives lower
   regret than a hard reset under regime changes.
H2 (RQ3). It does so without more false revisions when nothing changes.
H3 (RQ5). When a regime returns, recalling a retired model gives lower
   regret than relearning.
H4 (RQ6). The ordering holds in linear and nonlinear environments.

Expected null, from experiments 13 and 19: under mild shifts no adaptive
method need beat never adapting.

Controls. All conditions see identical states, noise and feedback, share
one decision rule (best predicted outcome; uniform random while any
action is unmodelled, which is experiment 19's fix for reset lock-in)
and are given the environment's correct functional form. Settings,
including the baselines', were chosen on seeds 1000-1011
(`calibration.py`) and evaluated on seeds 0-19.

Run: PYTHONPATH=. python experiments/exp21_adaptive_model_revision/run.py
"""
from __future__ import annotations

import math
import random
from collections import deque
from multiprocessing import get_context
from statistics import mean
from typing import Callable, Hashable

from environments.transworld import NUDGES, RegimeSchedule, ScheduledRegimeEnv
from experiments.exp21_adaptive_model_revision.baselines import (
    HardResetManager, OracleResetManager, ParallelChallengerManager,
)
from transintelligence.agents import ModelManager, RefittingModelManager
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, ModelDiagnostics, ModelSpec, RevisionAction,
)
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

ACTIONS = tuple(NUDGES)
N_TRIALS = 1600
WARMUP = 60
CHANGE = 600
SEEDS = tuple(range(20))
GAMMAS = {"linear": 0.0, "nonlinear": 0.3}
SHORT_WINDOW, LONG_WINDOW = 200, 800  # neither wins everywhere in calibration.py, so both are evaluated


def _step(after: float) -> Callable[[int], float]:
    return lambda t: 1.0 if t < CHANGE else after


def _ramp(after: float) -> Callable[[int], float]:
    return lambda t: 1.0 + (after - 1.0) * min(max((t - CHANGE) / 500.0, 0.0), 1.0)


# name -> (schedule, environment options)
SCENARIOS: dict[str, tuple[RegimeSchedule, dict]] = {
    "stationary": (RegimeSchedule("stationary", lambda t: 1.0), {}),
    "noise_burst": (RegimeSchedule("noise_burst", lambda t: 1.0,
                                   noise_multiplier=lambda t: 6.0 if CHANGE <= t < CHANGE + 40 else 1.0), {}),
    "abrupt_mild": (RegimeSchedule("abrupt_mild", _step(0.4), (CHANGE,)), {}),
    "abrupt_severe": (RegimeSchedule("abrupt_severe", _step(-1.0), (CHANGE,)), {}),
    "gradual_mild": (RegimeSchedule("gradual_mild", _ramp(0.4), (CHANGE,)), {}),
    "gradual_severe": (RegimeSchedule("gradual_severe", _ramp(-1.0), (CHANGE,)), {}),
    "recurring": (RegimeSchedule("recurring", lambda t: 1.0 if (t // 400) % 2 == 0 else -1.0, (400, 800, 1200)), {}),
    "high_noise": (RegimeSchedule("high_noise", _step(-1.0), (CHANGE,)), {"noise_sigma": 1.0}),
    "sparse_feedback": (RegimeSchedule("sparse_feedback", _step(-1.0), (CHANGE,)), {"feedback_probability": 0.25}),
    "delayed_feedback": (RegimeSchedule("delayed_feedback", _step(-1.0), (CHANGE,)), {"feedback_delay": 25}),
}


def form_for(gamma: float) -> FunctionalForm:
    return FunctionalForm.SIGNED_QUADRATIC if gamma else FunctionalForm.LINEAR


def governor(form: FunctionalForm, diagnostics: ModelDiagnostics | None = None, **config) -> AdaptiveModelGovernor:
    # Pinned to the rules this experiment tested; experiments 24 and 27 changed the defaults.
    return AdaptiveModelGovernor([ModelSpec.of(form)], GovernorConfig(**{"suspend_alpha": None, "local_alpha": None, **config}), diagnostics)


ManagerFactory = Callable[[FunctionalForm, RegimeSchedule], ModelManager]
CONDITIONS: dict[str, ManagerFactory] = {
    "A_never_adapts": lambda form, schedule: RefittingModelManager(form),
    "B_sliding_200": lambda form, schedule: RefittingModelManager(form, window=SHORT_WINDOW),
    "B_sliding_800": lambda form, schedule: RefittingModelManager(form, window=LONG_WINDOW),
    "C_cusum_reset": lambda form, schedule: HardResetManager(form),
    "C_cusum_recalibrated": lambda form, schedule: HardResetManager(form, burn_in=200, settle=40),
    "D_challenger_200": lambda form, schedule: ParallelChallengerManager(form, SHORT_WINDOW),
    "D_challenger_800": lambda form, schedule: ParallelChallengerManager(form, LONG_WINDOW),
    "E_governor": lambda form, schedule: governor(form),
    "oracle_reset": lambda form, schedule: OracleResetManager(form, schedule.change_points),
}


def choose(models: ModelManager, state: float, trial: int, rng: random.Random) -> tuple[Hashable, bool]:
    """The one decision rule all conditions share, identical to
    `AdaptiveAgent`'s at lookahead 1 (checked in the tests). The second
    value says whether the choice was forced exploration."""
    if trial < WARMUP or not models.reliable() or len(models.known_actions()) < len(ACTIONS):
        return rng.choice(ACTIONS), True
    return min(ACTIONS, key=lambda a: models.predict(state, a).mean ** 2), False


def simulate(factory: ManagerFactory, scenario: str, gamma: float, seed: int) -> dict[str, float]:
    schedule, options = SCENARIOS[scenario]
    env = ScheduledRegimeEnv(schedule, N_TRIALS, seed, gamma, **options)
    models = factory(form_for(gamma), schedule)
    rng = random.Random(f"{seed}/policy")
    regrets: list[float] = []
    replaced: list[int] = []
    pending: deque[tuple[int, Transition]] = deque()
    squared_error, inside, scored, optimal, cold_regret, cold_trials = 0.0, 0, 0, 0, 0.0, 0

    for trial in range(N_TRIALS):
        state = env.states[trial]
        action, forced = choose(models, state, trial, rng)
        prediction = models.predict(state, action)
        regret = env.regret(trial, action)
        regrets.append(regret)
        outcome = env.outcome(trial, action)
        if trial >= WARMUP:
            optimal += regret < 1e-9
            cold_regret += regret if forced else 0.0
            cold_trials += forced
            if prediction is not None:
                scored += 1
                squared_error += (prediction.mean - env.expected_next(trial, state, action)) ** 2
                inside += abs(outcome - prediction.mean) <= prediction.total_sigma
        if env.feedback[trial]:
            pending.append((trial + env.feedback_delay, Transition(state, action, outcome, trial)))
        while pending and pending[0][0] <= trial:
            if models.observe(pending.popleft()[1]).changed:
                replaced.append(trial)

    changes = schedule.change_points
    first = changes[0] if changes else N_TRIALS
    end = changes[1] if len(changes) > 1 else N_TRIALS
    after = [t for t in replaced if first <= t < end]
    nan = float("nan")
    metrics = {
        "regret": sum(regrets[WARMUP:]),
        "post_change_regret": sum(regrets[first:]) if changes else nan,
        "optimal_fraction": optimal / (N_TRIALS - WARMUP),
        "prediction_rmse": math.sqrt(squared_error / scored),
        "coverage_error": abs(inside / scored - math.erf(1 / math.sqrt(2))),
        "false_revisions": float(sum(t < first for t in replaced)),
        "revisions": float(len(replaced)),
        "adaptation_latency": float(after[0] - first) if after else nan,
        "detection_latency": nan,
        "recovery_time": _recovery_time(regrets, first, end) if changes else nan,
        "cold_start_regret": cold_regret,
        "cold_start_trials": float(cold_trials),
        "rows_fitted": float(models.rows_fitted),
    }
    if isinstance(models, HardResetManager):
        metrics["detection_latency"] = metrics["adaptation_latency"]
    if isinstance(models, AdaptiveModelGovernor):
        opened = [d.time for d in models.decisions if d.diagnosis is not None and d.diagnosis.calls_for_revision
                  and first <= d.time < end]
        metrics["detection_latency"] = float(opened[0] - first) if opened else nan
        metrics["rollbacks"] = float(sum(d.action is RevisionAction.ROLLBACK for d in models.decisions))
        metrics["overturning_refits"] = float(sum(bool(d.overturned) for d in models.decisions))  # for experiment 27
    if scenario == "recurring":
        for label, start in (("first_shift", 400), ("return_to_first", 800), ("return_to_second", 1200)):
            metrics[f"early_regret_{label}"] = sum(regrets[start:start + 100])
    return metrics


def _recovery_time(regrets: list[float], start: int, end: int, window: int = 50, tolerance: float = 0.1) -> float:
    """Trials until mean regret over the preceding `window` is within
    `tolerance` of its pre-change level; the regime's length if never."""
    before = mean(regrets[max(WARMUP, start - 200):start])
    for t in range(start + window, end + 1):
        if mean(regrets[t - window:t]) <= before + tolerance:
            return float(t - start)
    return float(end - start)


_FACTORIES: dict[str, ManagerFactory] = {}


def _job(job: tuple[str, str, str, int]) -> dict[str, float]:
    condition, scenario, environment, seed = job
    return simulate(_FACTORIES[condition], scenario, GAMMAS[environment], seed)


Results = dict[tuple[str, str, str], list[dict[str, float]]]


def run_all(conditions: dict[str, ManagerFactory], scenarios=tuple(SCENARIOS), environments=tuple(GAMMAS),
            seeds=SEEDS, processes: int = 4) -> Results:
    """Keyed by (condition, scenario, environment), one entry per seed.
    Forked workers inherit `_FACTORIES`, so factories may be lambdas."""
    _FACTORIES.clear()
    _FACTORIES.update(conditions)
    jobs = [(c, s, e, seed) for s in scenarios for e in environments for c in conditions for seed in seeds]
    if processes == 1:
        rows = [_job(j) for j in jobs]
    else:
        with get_context("fork").Pool(processes) as pool:
            rows = pool.map(_job, jobs, chunksize=8)
    results: Results = {}
    for (c, s, e, _), row in zip(jobs, rows):
        results.setdefault((c, s, e), []).append(row)
    return results


def average(rows: list[dict[str, float]], metric: str) -> float:
    values = [r[metric] for r in rows if not math.isnan(r.get(metric, float("nan")))]
    return mean(values) if values else float("nan")


def print_regret(results: Results, conditions, scenarios, environments) -> None:
    for e in environments:
        print(f"\n=== {e}: cumulative regret, mean [95% CI] over seeds ===")
        print(f"{'scenario':<17}" + "".join(f"{c:>26}" for c in conditions))
        for s in scenarios:
            cells = []
            for c in conditions:
                values = [r["regret"] for r in results[c, s, e]]
                low, high = mean_confidence_interval(values)
                cells.append(f"{mean(values):>9.1f} [{low:.0f}, {high:.0f}]".rjust(26))
            print(f"{s:<17}" + "".join(cells))


def print_comparisons(results: Results, reference: str, others, scenarios, environments) -> None:
    """Paired by seed; Holm-adjusted over every line printed."""
    keys = [(o, s, e) for o in others for e in environments for s in scenarios]
    tests = [compare_paired([r["regret"] for r in results[reference, s, e]], [r["regret"] for r in results[o, s, e]])
             for o, s, e in keys]
    print(f"\n=== {reference} minus each other condition, regret (negative favours {reference}) ===")
    print(f"{'against':<24}{'environment':<12}{'scenario':<17}{'difference':>11}  {'95% CI':<20}{'Holm p':>8}  verdict")
    for (o, s, e), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        verdict = "inconclusive" if p > 0.05 else ("better" if t.mean_difference < 0 else "WORSE")
        interval = f"[{t.low:.1f}, {t.high:.1f}]"
        print(f"{o:<24}{e:<12}{s:<17}{t.mean_difference:>11.1f}  {interval:<20}{p:>8.4f}  {verdict}")


SECONDARY = ("optimal_fraction", "prediction_rmse", "coverage_error", "false_revisions", "revisions",
             "detection_latency", "adaptation_latency", "recovery_time", "cold_start_regret", "rows_fitted")


def print_secondary(results: Results, conditions, scenarios, environments) -> None:
    for e in environments:
        print(f"\n=== {e}: secondary metrics, means over seeds (nan: not applicable or never happened) ===")
        print(f"{'scenario':<17}{'condition':<23}" + "".join(f"{m[:17]:>19}" for m in SECONDARY))
        for s in scenarios:
            for c in conditions:
                print(f"{s:<17}{c:<23}" + "".join(f"{average(results[c, s, e], m):>19.3f}" for m in SECONDARY))


def main() -> None:
    results = run_all(CONDITIONS)
    print_regret(results, CONDITIONS, SCENARIOS, GAMMAS)
    print_comparisons(results, "E_governor", [c for c in CONDITIONS if c not in ("E_governor", "oracle_reset")], SCENARIOS, GAMMAS)
    print_secondary(results, CONDITIONS, SCENARIOS, GAMMAS)
    print("\n=== recurring regimes: regret in the first 100 trials of each regime ===")
    labels = ("first_shift", "return_to_first", "return_to_second")
    print(f"{'environment':<12}{'condition':<23}" + "".join(f"{x:>18}" for x in labels) + f"{'rollbacks':>11}")
    for e in GAMMAS:
        for c in CONDITIONS:
            rows = results[c, "recurring", e]
            print(f"{e:<12}{c:<23}" + "".join(f"{average(rows, 'early_regret_' + x):>18.1f}" for x in labels)
                  + f"{average(rows, 'rollbacks'):>11.2f}")


if __name__ == "__main__":
    main()
