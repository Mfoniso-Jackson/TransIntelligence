"""Experiment 21, follow-up: why did CUSUM miss 6 of 15 severe shifts in
experiment 19? That experiment left the cause open.

Hypothesis. CUSUM detects a shift in a *mean*. A sign flip adds
`-2 * nudge(a)` to the residual, and nudges are symmetric about zero, so
pooled over actions the mean residual hardly moves; what grows is its
spread. CUSUM then fires only when the noisier series happens to wander
far enough. If so, the same detector on |residual|, whose mean does
shift, should catch every change without more false alarms.

Second hypothesis, added after the first was refuted: the threshold is
the problem. CUSUM sets it from the first 30 residuals, which come from
the first few barely-determined fits and are far larger than usual, most
of all for the three-coefficient model. Skipping the first `SETTLE`
trials before calibrating should then restore detection. A third row
also calibrates on 200 residuals instead of 30, since an estimate from
30 is too rough to hold for thousands of trials.

This replays experiment 19's own agents, seeds and settings unmodified,
up to their first reset, and only changes what is monitored.

Run: PYTHONPATH=. python experiments/exp21_adaptive_model_revision/monitoring_signal.py
"""
from __future__ import annotations

import random
from datetime import timedelta
from multiprocessing import get_context
from statistics import mean, pstdev

from environments.transworld import NonlinearRegimeShiftControlEnv, RegimeShiftControlEnv
from experiments.exp19_nonlinear_regime_shift.run import (
    ACTIONS, GAMMA, N_TRIALS, NOISE_SIGMA, REGIME_SHIFT_TRIAL, SEEDS, T0, WARMUP_TRIALS, NeverAdaptsAgent,
)
from experiments.exp13_regime_shift_world_model.run import NeverAdaptsAgent as LinearNeverAdaptsAgent
from transintelligence.core.states import State, StateHistory
from transintelligence.reasoning.temporal import CUSUMTemporalReasoner

# label -> (trials ignored before calibrating, residuals used to calibrate)
CALIBRATIONS = {"exp19": (0, 30), "settled": (200, 30), "settled+long": (200, 200)}


def residual_stream(seed: int, nonlinear: bool, scale: float) -> list[tuple[int, float]]:
    """A cumulative-refit agent is what the CUSUM agent is until its
    first detection, so both signals are judged on the same stream."""
    options = dict(noise_sigma=NOISE_SIGMA, regime_shift_trial=REGIME_SHIFT_TRIAL, post_shift_scale=scale, seed=seed)
    env = NonlinearRegimeShiftControlEnv(gamma=GAMMA, **options) if nonlinear else RegimeShiftControlEnv(**options)
    agent = NeverAdaptsAgent() if nonlinear else LinearNeverAdaptsAgent()
    rng = random.Random(seed + 60_000)
    stream = []
    for trial in range(N_TRIALS):
        state = env.observe().state
        action = rng.choice(ACTIONS) if trial < WARMUP_TRIALS else agent.choose_action(state, rng)
        info = env.step(action)
        if action in agent.model.known_actions():
            stream.append((trial, info.next_state - agent.model.predict(state, action)))
        agent.observe(trial, state, action, info.next_state)
    return stream


def first_alarm(stream: list[tuple[int, float]], absolute: bool, start: int, burn_in: int) -> int | None:
    stream = [(t, r) for t, r in stream if t >= start]
    history = StateHistory([State("r", {"r": abs(r) if absolute else r}, T0 + timedelta(seconds=t), id="") for t, r in stream])
    changes = CUSUMTemporalReasoner(burn_in).change_points(history, "r")
    return int((changes[0] - T0).total_seconds()) if changes else None


def _job(job):
    seed, nonlinear, scale = job
    stream = residual_stream(seed, nonlinear, scale)
    after = [r for t, r in stream if REGIME_SHIFT_TRIAL <= t < REGIME_SHIFT_TRIAL + 100]
    alarms = {(signal, label): first_alarm(stream, signal == "absolute", *settings)
              for signal in ("signed", "absolute") for label, settings in CALIBRATIONS.items()}
    return {**alarms, "mean": abs(mean(after)), "spread": pstdev(after),
            "calibration_sd": {label: pstdev([r for t, r in stream if t >= start][:n])
                               for label, (start, n) in CALIBRATIONS.items()}}


def main() -> None:
    settings = [(n, s) for n in (False, True) for s in (1.0, 0.4, -1.0)]
    jobs = [(seed, n, s) for n, s in settings for seed in SEEDS]
    with get_context("fork").Pool(4) as pool:
        rows = dict(zip(jobs, pool.map(_job, jobs)))
    print(f"{'model':<10}{'shift':<11}{'calibration':<14}{'signal':<10}{'detected':>9}{'missed':>8}{'latency':>9}{'false alarms':>14}"
          f"{'calibration sd':>16}{'|mean r| after':>16}{'sd r after':>12}")
    for nonlinear, scale in settings:
        group = [rows[seed, nonlinear, scale] for seed in SEEDS]
        for calibration in CALIBRATIONS:
            for signal in ("signed", "absolute"):
                alarms = [g[signal, calibration] for g in group]
                false = sum(a is not None and (a < REGIME_SHIFT_TRIAL or scale == 1.0) for a in alarms)
                hits = [a - REGIME_SHIFT_TRIAL for a in alarms
                        if a is not None and a >= REGIME_SHIFT_TRIAL and scale != 1.0]
                label = {1.0: "none", 0.4: "mild", -1.0: "sign flip"}[scale]
                print(f"{'nonlinear' if nonlinear else 'linear':<10}{label:<11}{calibration:<14}"
                      f"{signal:<10}{len(hits):>6}/15{0 if scale == 1.0 else 15 - len(hits) - false:>8}{mean(hits) if hits else float('nan'):>9.1f}{false:>11}/15"
                      f"{mean(g['calibration_sd'][calibration] for g in group):>16.2f}"
                      f"{mean(g['mean'] for g in group):>16.3f}{mean(g['spread'] for g in group):>12.2f}")


if __name__ == "__main__":
    main()
