"""Experiment 21, follow-up: the main run gives every condition the
right functional form. Here a linear model faces the nonlinear
environment and nothing ever changes, so the only fault is the model's
own form. Can the governor recognise that and move to the right one?

Run: PYTHONPATH=. python experiments/exp21_adaptive_model_revision/misspecification.py
"""
from __future__ import annotations

import random
from collections import Counter
from statistics import mean

from environments.transworld import ScheduledRegimeEnv
from experiments.exp21_adaptive_model_revision.run import (
    GAMMAS, N_TRIALS, SCENARIOS, SEEDS, choose, print_comparisons, print_regret, run_all,
)
from transintelligence.agents import RefittingModelManager
from transintelligence.meta_intelligence import AdaptiveModelGovernor, GovernorConfig, ModelSpec
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

LINEAR, QUADRATIC = FunctionalForm.LINEAR, FunctionalForm.SIGNED_QUADRATIC


def governor_with_both() -> AdaptiveModelGovernor:
    return AdaptiveModelGovernor([ModelSpec.of(LINEAR), ModelSpec.of(QUADRATIC)], GovernorConfig(suspend_alpha=None, local_alpha=None))


CONDITIONS = {
    "linear_cumulative": lambda form, schedule: RefittingModelManager(LINEAR),
    "linear_governor": lambda form, schedule: AdaptiveModelGovernor([ModelSpec.of(LINEAR)], GovernorConfig(suspend_alpha=None, local_alpha=None)),
    "form_seeking_governor": lambda form, schedule: governor_with_both(),
    "right_form_from_start": lambda form, schedule: RefittingModelManager(QUADRATIC),
}


def final_form(seed: int, gamma: float) -> tuple[str, int | None, str | None]:
    """The form serving at the end, when it first served and why."""
    env = ScheduledRegimeEnv(SCENARIOS["stationary"][0], N_TRIALS, seed, gamma)
    governor, rng, first = governor_with_both(), random.Random(f"{seed}/policy"), None
    label = None
    for t in range(N_TRIALS):
        action, _ = choose(governor, env.states[t], t, rng)
        governor.observe(Transition(env.states[t], action, env.outcome(t, action), t))
        serving = governor.registry.serving
        if first is None and serving is not None and serving.model_type == QUADRATIC.value:
            first, label = t, governor.decisions[-1].diagnosis.pattern.value
    return governor.registry.serving.model_type, first, label


def main() -> None:
    results = run_all(CONDITIONS, ("stationary",), ("nonlinear",))
    print_regret(results, CONDITIONS, ("stationary",), ("nonlinear",))
    print_comparisons(results, "form_seeking_governor", [c for c in CONDITIONS if c != "form_seeking_governor"],
                      ("stationary",), ("nonlinear",))
    for environment, gamma in GAMMAS.items():
        rows = [final_form(seed, gamma) for seed in SEEDS]
        times = [t for _, t, _ in rows if t is not None]
        print(f"\n{environment} truth: final form {dict(Counter(f for f, _, _ in rows))}; "
              f"ever quadratic {len(times)}/{len(SEEDS)}"
              + (f", first at trial {mean(times):.0f} on average" if times else "")
              + f"; diagnosis at that point {dict(Counter(d for _, _, d in rows if d))}")


if __name__ == "__main__":
    main()
