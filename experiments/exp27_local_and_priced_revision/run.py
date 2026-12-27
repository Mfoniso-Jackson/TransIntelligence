"""Experiment 27 -- should a governor revise only what changed, and only
when that is worth its price? (docs/adaptive-model-governance.md)

So far the governor discarded everything it knew before a change, even
about actions the change did not touch, and used one evidence threshold
whatever a revision cost. Two additions are tested, each optional:

- *local*: at every fit, an action's older data is kept unless its newer
  data contradicts it (`still_valid`, level 0.01).
- *priced*: a challenger must also be expected to repay the price of
  replacing the model over the remaining trials (`RevisionValue`).

Hypotheses, fixed before running on the evaluation seeds:

H1. When one action changes, local revision has lower regret than whole.
H2. So it has under mild change, where the governor has lost to never
    adapting, because weakly affected actions keep their data.
H3. When every action changes substantially it is not materially worse:
    the upper end of the 95% interval of the difference is below 10% of
    whole revision's regret. High noise, where the governor has lost to
    the reset, is among these scenarios.
H4. At prices of 100 and 500 per revision, a local governor that knows
    the price has lower cost over all scenarios than one that does not.

"Revision" means replacing the serving model, as in experiment 26. Later
refits can also overturn old knowledge about an action. Both governors do
that, so H4 is also reported with those refits charged ("strict").

`local_alpha` was chosen on seeds 1000-1007 (`calibration.py`), on which
the pricing rule was developed too. Evaluation uses seeds 400-429, unseen
so far. Other settings are those of experiments 21 and 24.

Run: PYTHONPATH=. python experiments/exp27_local_and_priced_revision/run.py
"""
from __future__ import annotations

from statistics import mean

from experiments.exp21_adaptive_model_revision.run import (
    CONDITIONS as EXP21_CONDITIONS, GAMMAS, N_TRIALS, SCENARIOS, average, print_comparisons, print_regret,
    print_secondary, run_all,
)
from experiments.exp26_local_and_costly_revision.run import LOCAL
from transintelligence.evaluation import compare_paired, holm_adjust
from transintelligence.meta_intelligence import AdaptiveModelGovernor, GovernorConfig, ModelSpec, RevisionValue

SEEDS = tuple(range(400, 430))
LOCAL_ALPHA = 0.01
PRICES = (100, 500)
MARGIN = 0.10
MILD = ("abrupt_mild", "gradual_mild")
SUBSTANTIAL = ("abrupt_severe", "gradual_severe", "recurring", "high_noise", "sparse_feedback")
ALL_SCENARIOS = ("stationary", "noise_burst", *MILD, *SUBSTANTIAL, *LOCAL)


def make(local_alpha: float | None, price: float | None = None):
    """A manager factory: the governor, with either addition on or off."""
    def factory(form, schedule):
        value = None if price is None else RevisionValue(price, lambda x: -x * x, N_TRIALS)
        config = GovernorConfig(suspend_alpha=0.05, local_alpha=local_alpha)
        return AdaptiveModelGovernor([ModelSpec.of(form)], config, value=value)
    return factory


CONDITIONS = {
    "local": make(LOCAL_ALPHA),
    "whole": make(None),
    "A_never_adapts": EXP21_CONDITIONS["A_never_adapts"],
    "C_cusum_recalibrated": EXP21_CONDITIONS["C_cusum_recalibrated"],
}
PRICED = {f"{name}_priced_{p}": make(alpha, p) for p in PRICES for name, alpha in (("local", LOCAL_ALPHA), ("whole", None))}


def register() -> None:
    SCENARIOS.update(LOCAL)


def print_margins(results) -> None:
    print(f"\n=== H3: is local within {MARGIN:.0%} of whole when all actions change substantially? ===")
    for e in GAMMAS:
        for s in SUBSTANTIAL:
            new, old = ([r["regret"] for r in results[c, s, e]] for c in ("local", "whole"))
            t, base = compare_paired(new, old), mean(old)
            print(f"{e:<11}{s:<17}difference {t.mean_difference / base:>7.1%}   upper limit {t.high / base:>7.1%}   "
                  f"{'within' if t.high < MARGIN * base else 'NOT SHOWN'}")


def print_prices(results) -> None:
    def cost(condition, environment, price, strict):
        rows = zip(*(results[condition, s, environment] for s in ALL_SCENARIOS))
        return [mean(r["regret"] + price * (r["revisions"] + strict * r.get("overturning_refits", 0.0)) for r in seed)
                for seed in rows]

    keys = [(strict, p, e, o) for strict in (False, True) for p in PRICES for e in GAMMAS
            for o in ("local", "whole", f"whole_priced_{p}", "A_never_adapts", "C_cusum_recalibrated")]
    tests = [compare_paired(cost(f"local_priced_{p}", e, p, strict), cost(o, e, p, strict)) for strict, p, e, o in keys]
    print("\n=== H4: regret plus price per revision, mean over all scenarios, local_priced minus each other ===")
    for (strict, p, e, o), t, adjusted in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{'strict' if strict else 'main':<8}{p:<5}{e:<11}{o:<22}{mean(cost(f'local_priced_{p}', e, p, strict)):>6.0f} vs "
              f"{mean(cost(o, e, p, strict)):>6.0f}   {t.mean_difference:>7.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<17}p={adjusted:.4f}")


def main() -> None:
    register()
    results = run_all({**CONDITIONS, **PRICED}, ALL_SCENARIOS, seeds=SEEDS)
    print_regret(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)
    print_comparisons(results, "local", list(CONDITIONS)[1:], ALL_SCENARIOS, GAMMAS)
    print_margins(results)
    print_prices(results)
    print("\n=== replacements + refits that overturned an action, per run ===")
    for e in GAMMAS:
        for s in ALL_SCENARIOS:
            print(f"{e:<11}{s:<17}" + "  ".join(
                f"{c} {average(results[c, s, e], 'revisions'):.1f}+{average(results[c, s, e], 'overturning_refits'):.1f}"
                for c in ("local", "whole", *PRICED)))
    print_secondary(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
