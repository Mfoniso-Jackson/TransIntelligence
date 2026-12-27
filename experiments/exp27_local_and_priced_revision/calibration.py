"""Chooses experiment 27's `local_alpha`, on seeds 1000-1007 only.

Run: PYTHONPATH=. python experiments/exp27_local_and_priced_revision/calibration.py
"""
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import GAMMAS, average, run_all
from experiments.exp27_local_and_priced_revision.run import ALL_SCENARIOS, make, register


def main() -> None:
    register()
    conditions = {"whole": make(None), **{f"local {a}": make(a) for a in (0.05, 0.01, 0.001)}}
    results = run_all(conditions, ALL_SCENARIOS, seeds=tuple(range(1000, 1008)))
    print("mean regret; mean number of replacements")
    for e in GAMMAS:
        for s in ALL_SCENARIOS:
            print(f"{e:<11}{s:<17}" + "".join(
                f"{c:>12}: {average(results[c, s, e], 'regret'):>5.0f}; {average(results[c, s, e], 'revisions'):.1f}"
                for c in conditions))
        print(f"{e:<11}{'mean':<17}" + "".join(
            f"{c:>12}: {mean(average(results[c, s, e], 'regret') for s in ALL_SCENARIOS):>5.0f}     " for c in conditions))


if __name__ == "__main__":
    main()
