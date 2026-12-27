"""Chooses experiment 30's two settings on seeds 1000-1007: the evidence
needed to revise, and the retries of each action after a revision. The
criterion is the lowest geometric mean of regret over all settings, short
scenarios and long worlds counting equally. Retries are only made in the
short scenarios. See `run.py` for why its first choice was not taken.

Run: PYTHONPATH=. python experiments/exp30_per_action_governor/calibration.py
"""
import math
from itertools import product
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import GAMMAS, average, run_all
from experiments.exp28_self_model.run import ALL_SCENARIOS, register
from experiments.exp29_long_lived_self_model.run import PATTERNS
from experiments.exp30_per_action_governor import run as experiment
from experiments.exp30_per_action_governor.run import WORLDS, per_action, run_long


def main() -> None:
    register()
    conditions = {f"evidence {e}, retries {k}": per_action(e, k) for e, k in product((6.0, 10.0, 14.0), (0, 1))}
    conditions["no_shift 10"] = per_action(keep_shifted=False)
    short = run_all(conditions, ALL_SCENARIOS, seeds=tuple(range(1000, 1008)))
    experiment._LONG_MAKERS = conditions
    seeds = tuple(range(1000, 1004))
    long = run_long(tuple(conditions), seeds)
    for c in conditions:
        s = [average(short[c, x, e], "regret") for x in ALL_SCENARIOS for e in GAMMAS]
        l = [mean(long[c, w, p, e, seed]["regret"] for seed in seeds) for w in WORLDS for p in PATTERNS for e in GAMMAS]
        logs = [mean(map(math.log, v)) for v in (s, l)]
        print(f"{c:<25}short {math.exp(logs[0]):>6.1f}  long {math.exp(logs[1]):>6.0f}  together {math.exp(mean(logs)):>6.1f}")


if __name__ == "__main__":
    main()
