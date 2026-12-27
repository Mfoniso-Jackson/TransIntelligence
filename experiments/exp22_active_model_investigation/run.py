"""Experiment 22 -- when observing costs something, is it better to look
at random, on a schedule, when uncertain, or when the answer is worth
the price? (docs/adaptive-model-governance.md)

Setting. After `TRAIN` observed trials the agent stops seeing what its
actions lead to. It still pays for bad ones. At any step it may buy one
probe, at a fixed cost: the outcome of an action of its choice in the
current state. Total loss is regret plus probe cost. Every policy feeds
the same model governor, so only the choice of probes differs.

Hypotheses, fixed before running on the evaluation seeds:

H1. Value-of-information (VOI) investigation gives lower total loss than
    random, periodic and uncertainty-triggered investigation.
H2. VOI needs less retuning: settings chosen in linear environments at
    one probe price carry over to nonlinear environments and to another
    price better than the other policies' settings do.
H3. No policy beats never looking when nothing changes.

Controls. Each policy family gets five settings, chosen on calibration
seeds 1000-1007 by total loss; evaluation uses seeds 0-19. VOI and the
uncertainty policy share one belief about change, so they differ only in
whether uncertainty is weighed by its effect on decisions. VOI is told
the probe price. The others are not, but are tuned at that price.

Run: PYTHONPATH=. python experiments/exp22_active_model_investigation/run.py
"""
from __future__ import annotations

import math
import random
from multiprocessing import get_context
from statistics import mean
from typing import Callable

from environments.transworld import NUDGES, RegimeSchedule, ScheduledRegimeEnv
from experiments.exp21_adaptive_model_revision.run import SCENARIOS as EXP21_SCENARIOS
from experiments.exp21_adaptive_model_revision.run import form_for
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, ModelDiagnostics, ModelSpec, PeriodicInvestigator, RandomInvestigator,
    UncertaintyInvestigator, ValueOfInformationInvestigator,
)
from transintelligence.prediction import Transition

ACTIONS = tuple(NUDGES)
N_TRIALS = 1600
TRAIN = 120
GAMMAS = {"linear": 0.0, "nonlinear": 0.3}
SCENARIOS = ("stationary", "abrupt_mild", "abrupt_severe", "recurring")
HAZARD, SHIFT_SIGMA = 1 / 500, 1.0  # assumed by both belief-based policies; neither is told the truth
CALIBRATION_SEEDS = tuple(range(1000, 1008))
SEEDS = tuple(range(20))
PRICE, OTHER_PRICE = 0.5, 2.0


def utility(position: float) -> float:
    return -position * position


# family -> (settings, factory(setting, price, seed))
FAMILIES: dict[str, tuple[tuple[float, ...], Callable]] = {
    "never": ((0.0,), lambda v, price, seed: RandomInvestigator(0.0, random.Random(0))),
    "random": ((0.1, 0.2, 0.4, 0.8, 1.0), lambda v, price, seed: RandomInvestigator(v, random.Random(f"{seed}/probe"))),
    "periodic": ((20, 10, 5, 2, 1), lambda v, price, seed: PeriodicInvestigator(int(v))),
    "uncertainty": ((0.1, 0.2, 0.3, 0.5, 0.8), lambda v, price, seed: UncertaintyInvestigator(v, HAZARD, SHIFT_SIGMA)),
    "voi": ((1 / 4000, 1 / 2000, 1 / 1000, 1 / 500, 1 / 200),
            lambda v, price, seed: ValueOfInformationInvestigator(price, utility, v, SHIFT_SIGMA, N_TRIALS)),
}


def simulate(family: str, setting: float, scenario: str, environment: str, price: float, seed: int) -> dict[str, float]:
    schedule: RegimeSchedule = EXP21_SCENARIOS[scenario][0]
    gamma = GAMMAS[environment]
    env = ScheduledRegimeEnv(schedule, N_TRIALS, seed, gamma)
    investigator = FAMILIES[family][1](setting, price, seed)
    # Probes are scarce, so the governor reviews sooner and on fewer of them.
    models = AdaptiveModelGovernor([ModelSpec.of(form_for(gamma))],
                                   GovernorConfig(review_interval=5, min_challenge_evaluations=5, suspend_alpha=None, local_alpha=None),
                                   ModelDiagnostics(min_observations=10, recent=5, calibration_windows=(10, 20, 60)))
    # The same tracker watches every policy's probes, to score information alike.
    meter = UncertaintyInvestigator(math.inf, HAZARD, SHIFT_SIGMA)
    rng = random.Random(f"{seed}/policy")
    regret = squared_error = information = 0.0
    probes, revised = 0, []

    for trial in range(N_TRIALS):
        state = env.states[trial]
        if trial < TRAIN:
            action = rng.choice(ACTIONS)
            models.observe(Transition(state, action, env.outcome(trial, action), trial))
            continue
        probe = investigator.propose(state, models, ACTIONS, trial)
        if probe is not None:
            probes += 1
            prediction = models.predict(state, probe.action)
            transition = Transition(state, probe.action, env.outcome(trial, probe.action), trial)
            if prediction is not None:
                information += 0.5 * math.log1p(meter.variance(prediction, trial) / prediction.aleatoric_sigma ** 2)
            investigator.observe(prediction, transition)
            meter.observe(prediction, transition)
            if models.observe(transition).changed:
                revised.append(trial)
                investigator.revised(models, ACTIONS, trial)
                meter.revised(models, ACTIONS, trial)
        if not models.reliable() or len(models.known_actions()) < len(ACTIONS):
            action = rng.choice(ACTIONS)
        else:
            predictions = [models.predict(state, a) for a in ACTIONS]
            action = min(predictions, key=lambda p: p.mean ** 2).action
            squared_error += mean((p.mean - env.expected_next(trial, state, p.action)) ** 2 for p in predictions)
        regret += env.regret(trial, action)

    first = schedule.change_points[0] if schedule.change_points else N_TRIALS
    after = [t for t in revised if t >= first]
    return {
        "loss": regret + price * probes, "regret": regret, "probes": float(probes), "information": information,
        "prediction_rmse": math.sqrt(squared_error / (N_TRIALS - TRAIN)),
        "identified": float(bool(after)), "time_to_identify": float(after[0] - first) if after else float("nan"),
    }


def _job(job) -> dict[str, float]:
    return simulate(*job)


def run_jobs(jobs: list[tuple], processes: int = 4) -> dict[tuple, dict[str, float]]:
    if processes == 1:
        return {j: _job(j) for j in jobs}
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_job, jobs, chunksize=4)))


def calibrate(environment: str, price: float) -> dict[str, float]:
    """Each family's setting with the lowest mean loss over all scenarios."""
    jobs = [(f, v, s, environment, price, seed) for f, (values, _) in FAMILIES.items() for v in values
            for s in SCENARIOS for seed in CALIBRATION_SEEDS]
    out = run_jobs(jobs)
    chosen = {}
    print(f"\ncalibration, {environment}, price {price}: mean total loss by setting")
    for f, (values, _) in FAMILIES.items():
        losses = {v: mean(out[f, v, s, environment, price, seed]["loss"] for s in SCENARIOS for seed in CALIBRATION_SEEDS)
                  for v in values}
        chosen[f] = min(losses, key=losses.get)
        print(f"  {f:<12}" + "  ".join(f"{v:.4g}: {x:.0f}" for v, x in losses.items()) + f"   -> {chosen[f]:.4g}")
    return chosen


def average(rows: list[dict[str, float]], metric: str) -> float:
    values = [r[metric] for r in rows if not math.isnan(r[metric])]
    return mean(values) if values else float("nan")


def main() -> None:
    tuned = {("linear", PRICE): calibrate("linear", PRICE),
             ("nonlinear", PRICE): calibrate("nonlinear", PRICE),
             ("linear", OTHER_PRICE): calibrate("linear", OTHER_PRICE)}
    source = tuned["linear", PRICE]

    def rows(setting, family, scenario, environment, price):
        return [out[family, setting, scenario, environment, price, seed] for seed in SEEDS]

    needed = {(f, settings[f], s, e, p, seed) for (e, p), native in tuned.items() for settings in (native, source)
              for f in FAMILIES for s in SCENARIOS for seed in SEEDS}
    out = run_jobs(sorted(needed))

    for environment in GAMMAS:
        native = tuned[environment, PRICE]
        print(f"\n=== {environment}, price {PRICE}, settings tuned there ===")
        print(f"{'scenario':<15}{'policy':<13}{'total loss [95% CI]':>27}{'regret':>9}{'probes':>8}{'info/nats':>11}"
              f"{'pred rmse':>11}{'identified':>12}{'time':>7}{'regret saved/probe':>20}")
        for s in SCENARIOS:
            baseline = average(rows(native["never"], "never", s, environment, PRICE), "regret")
            for f in FAMILIES:
                group = rows(native[f], f, s, environment, PRICE)
                low, high = mean_confidence_interval([r["loss"] for r in group])
                probes = average(group, "probes")
                saved = (baseline - average(group, "regret")) / probes if probes else float("nan")
                print(f"{s:<15}{f:<13}{average(group, 'loss'):>11.0f} {f'[{low:.0f}, {high:.0f}]':>15}"
                      f"{average(group, 'regret'):>9.0f}{probes:>8.0f}{average(group, 'information'):>11.1f}"
                      f"{average(group, 'prediction_rmse'):>11.2f}{average(group, 'identified'):>12.2f}"
                      f"{average(group, 'time_to_identify'):>7.0f}{saved:>20.2f}")

    print("\n=== H1: VOI minus each other policy, total loss, paired by seed (Holm over all lines) ===")
    keys = [(e, s, f) for e in GAMMAS for s in SCENARIOS for f in FAMILIES if f != "voi"]
    tests = []
    for e, s, f in keys:
        native = tuned[e, PRICE]
        tests.append(compare_paired([r["loss"] for r in rows(native["voi"], "voi", s, e, PRICE)],
                                    [r["loss"] for r in rows(native[f], f, s, e, PRICE)]))
    for (e, s, f), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        verdict = "inconclusive" if p > 0.05 else ("better" if t.mean_difference < 0 else "WORSE")
        interval = f"[{t.low:.0f}, {t.high:.0f}]"
        print(f"{e:<11}{s:<15}{f:<13}{t.mean_difference:>9.0f}  {interval:<18}p={p:.4f}  {verdict}")

    print("\n=== H2: extra loss from keeping settings tuned on (linear, price 0.5), mean over scenarios ===")
    for (e, price), native in tuned.items():
        if (e, price) == ("linear", PRICE):
            continue
        for f in FAMILIES:
            if f == "never":
                continue
            kept = [mean(out[f, source[f], s, e, price, seed]["loss"] for s in SCENARIOS) for seed in SEEDS]
            retuned = [mean(out[f, native[f], s, e, price, seed]["loss"] for s in SCENARIOS) for seed in SEEDS]
            t = compare_paired(kept, retuned)
            print(f"{e:<11}price {price:<5}{f:<13}kept {source[f]:<8.4g}loss {mean(kept):>7.0f}   retuned {native[f]:<8.4g}"
                  f"loss {mean(retuned):>7.0f}   extra {t.mean_difference:>6.0f} [{t.low:.0f}, {t.high:.0f}]")


if __name__ == "__main__":
    main()
