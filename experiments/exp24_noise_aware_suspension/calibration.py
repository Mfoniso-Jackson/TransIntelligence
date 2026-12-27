"""Chooses experiment 24's one new setting, `suspend_alpha`, on seeds
1000-1011, which the evaluation never uses. Prints mean regret.

Run: PYTHONPATH=. python experiments/exp24_noise_aware_suspension/calibration.py
"""
from experiments.exp21_adaptive_model_revision.run import GAMMAS, average, governor, run_all
from experiments.exp24_noise_aware_suspension.run import register_scenarios

VARIANTS = {"magnitude": {"suspend_alpha": None}, "never": {"suspend_mean_z2": None},
            **{f"a{a}": {"suspend_alpha": a} for a in (0.1, 0.05, 0.01, 0.002)}}
SCENARIOS = ("noise_burst", "long_burst", "loud_burst", "change_in_burst", "abrupt_severe", "recurring",
             "high_noise", "stationary")


def main() -> None:
    register_scenarios()
    factories = {k: (lambda form, schedule, v=v: governor(form, **v)) for k, v in VARIANTS.items()}
    results = run_all(factories, SCENARIOS, seeds=range(1000, 1012))
    for e in GAMMAS:
        print(e, *VARIANTS, sep="\t")
        for s in SCENARIOS:
            print(s.ljust(16), *(round(average(results[c, s, e], "regret")) for c in VARIANTS), sep="\t")


if __name__ == "__main__":
    main()
