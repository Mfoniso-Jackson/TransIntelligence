"""Chooses experiment 28's settings, on seeds 1000-1007 only: the one
with the lowest regret summed over both environments.

Run: PYTHONPATH=. python experiments/exp28_self_model/calibration.py
"""
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import GAMMAS, average, run_all
from experiments.exp28_self_model.run import ALL_SCENARIOS, make, register, self_model
from transintelligence.meta_intelligence import RecheckInvestigator


def main() -> None:
    register()
    conditions = {"governor": make(), **{f"recheck {k}": make(lambda k=k: RecheckInvestigator(k)) for k in (2, 3, 4)},
                  **{f"shift {x}": make(self_model(x)) for x in (0.5, 1.0, 2.0)}}
    results = run_all(conditions, ALL_SCENARIOS, seeds=tuple(range(1000, 1008)))
    print("mean regret over all scenarios: " + ", ".join(GAMMAS))
    for c in conditions:
        print(f"{c:<12}" + "".join(f"{mean(average(results[c, s, e], 'regret') for s in ALL_SCENARIOS):>8.0f}" for e in GAMMAS))


if __name__ == "__main__":
    main()
