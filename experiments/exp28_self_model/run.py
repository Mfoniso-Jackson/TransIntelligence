"""Experiment 28 -- does a governor that models the limits of its own
answers choose better? The first, narrow test of Phase 9
(docs/phase9-self-model.md).

The question proposed for this phase was whether an agent that knows its
own detection delay and false-alarm rate would fix the governor's two
remaining failures: it loses to never adapting under mild linear change,
and to a calibrated reset under high nonlinear noise. Exploration on the
calibration seeds suggested not. The governor is not mainly late. After
switching it acts greedily on answers it has not checked since the
change, which the reset is forced to do. So two things are tested:

- the proposed premise, by an upper bound: the best evidence threshold or
  waiting time picked per scenario *in hindsight*, which no estimate of
  delay or false alarms could improve on within that menu;
- a self-model of what the governor has and has not checked
  (`SelfModelInvestigator`), against a fixed schedule that simply retries
  every action three times (`RecheckInvestigator`).

Hypotheses, fixed before running on the evaluation seeds:

H1. Even the hindsight-best setting stays worse than never adapting in
    both mild linear scenarios, and than the reset in high nonlinear noise.
H2. The self-model lowers the governor's regret in those three.
H3. Elsewhere it is not materially worse than the governor without it:
    the upper end of the 95% interval is below 10% of that regret.
H4. Over all scenarios it has lower mean regret than the fixed schedule,
    and than itself without knowledge of where answers come from
    ("stated_only": it trusts each prediction's stated uncertainty).

A self-model earns its place only if H2 and H4 hold. The calibration
seeds did not suggest that H4 would in the linear environment.

One setting per policy (3 retries; shift 2.0), shared by both
environments, was chosen on seeds 1000-1007 (`calibration.py`), on which
the self-model was also developed. Evaluation uses seeds 500-529, unseen
so far. The self-model is told how many trials remain; the others are not.

Run: PYTHONPATH=. python experiments/exp28_self_model/run.py
"""
from __future__ import annotations

from statistics import mean

from experiments.exp21_adaptive_model_revision import run as exp21
from experiments.exp21_adaptive_model_revision.run import (
    ACTIONS, CONDITIONS as EXP21_CONDITIONS, GAMMAS, N_TRIALS, SCENARIOS, WARMUP, average, print_comparisons,
    print_regret, print_secondary, run_all,
)
from experiments.exp26_local_and_costly_revision.run import LOCAL
from transintelligence.evaluation import compare_paired, holm_adjust
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, ModelSpec, RecheckInvestigator, SelfAssessment, SelfModel,
    SelfModelInvestigator,
)

SEEDS = tuple(range(500, 530))
CHECKS, SHIFT, MARGIN = 3, 2.0, 0.10
ALL_SCENARIOS = ("stationary", "noise_burst", "abrupt_mild", "gradual_mild", "abrupt_severe", "gradual_severe",
                 "recurring", "high_noise", "sparse_feedback", *LOCAL)
# The failures to be fixed: (environment, scenario, who wins there now)
FAILURES = (("linear", "abrupt_mild", "A_never_adapts"), ("linear", "gradual_mild", "A_never_adapts"),
            ("nonlinear", "high_noise", "C_cusum_recalibrated"))
THRESHOLDS = {
    "alpha 0.5": {"alpha": 0.5}, "alpha 0.1": {"alpha": 0.1}, "alpha 1e-4": {"alpha": 1e-4}, "alpha 1e-8": {"alpha": 1e-8},
    "no evidence": {"require_evidence": False}, "wait 20": {"min_challenge_evaluations": 20},
    "wait 40": {"min_challenge_evaluations": 40},
}


class StatedOnly(SelfModelInvestigator):
    """Ablation: does not know that some answers predate the change."""

    def assess(self, models):
        return {a: SelfAssessment(False, 0, 0.0, 0.0, s.unlearned) for a, s in models.answer_sources().items()}


def make(investigator=None, **config):
    def factory(form, schedule):
        models = AdaptiveModelGovernor([ModelSpec.of(form)],
                                       GovernorConfig(**{"suspend_alpha": 0.05, "local_alpha": 0.01, **config}))
        models.investigator = investigator() if investigator else None
        return models
    return factory


def self_model(shift: float = SHIFT, cls=SelfModelInvestigator):
    return lambda: cls(SelfModel(shift), lambda x: -x * x, N_TRIALS)


CONDITIONS = {
    "self_model": make(self_model()),
    "governor": make(),
    "recheck_3": make(lambda: RecheckInvestigator(CHECKS)),
    "stated_only": make(self_model(cls=StatedOnly)),
    "A_never_adapts": EXP21_CONDITIONS["A_never_adapts"],
    "C_cusum_recalibrated": EXP21_CONDITIONS["C_cusum_recalibrated"],
}

_greedy = exp21.choose


def choose(models, state, trial, rng):
    """Experiment 21's decision rule, unless a retry is proposed."""
    investigator = getattr(models, "investigator", None)
    if investigator is not None and trial >= WARMUP and models.reliable():
        probe = investigator.propose(state, models, ACTIONS, trial)
        if probe is not None:
            return probe.action, True
    return _greedy(models, state, trial, rng)


def register() -> None:
    SCENARIOS.update(LOCAL)
    exp21.choose = choose


def print_premise(results) -> None:
    print("\n=== H1: the best setting in hindsight, against the method that wins there now ===")
    rows = []
    for e, s, winner in FAILURES:
        regret = {c: [r["regret"] for r in results[c, s, e]] for c in ("governor", *THRESHOLDS, winner)}
        best = min(("governor", *THRESHOLDS), key=lambda c: mean(regret[c]))
        rows.append((e, s, winner, regret, best, compare_paired(regret[best], regret[winner])))
    for (e, s, winner, regret, best, t), p in zip(rows, holm_adjust([r[-1].p_value for r in rows])):
        print(f"{e:<11}{s:<14}" + "  ".join(f"{c}: {mean(v):.0f}" for c, v in regret.items()))
        print(f"{'':<25}best: {best}; minus {winner}: {t.mean_difference:.0f} [{t.low:.0f}, {t.high:.0f}]  p={p:.4f}")


def print_margins(results) -> None:
    print(f"\n=== H3: elsewhere, is the self-model within {MARGIN:.0%} of the governor without it? ===")
    for e in GAMMAS:
        for s in ALL_SCENARIOS:
            if any((e, s) == f[:2] for f in FAILURES):
                continue
            new, old = ([r["regret"] for r in results[c, s, e]] for c in ("self_model", "governor"))
            t, base = compare_paired(new, old), mean(old)
            print(f"{e:<11}{s:<17}difference {t.mean_difference / base:>7.1%}   upper limit {t.high / base:>7.1%}   "
                  f"{'within' if t.high < MARGIN * base else 'NOT SHOWN'}")


def print_means(results) -> None:
    print("\n=== H4: mean regret over all scenarios, self_model minus each other ===")

    def means(c, e):
        return [mean(r["regret"] for r in seed) for seed in zip(*(results[c, s, e] for s in ALL_SCENARIOS))]

    keys = [(e, o) for e in GAMMAS for o in list(CONDITIONS)[1:]]
    tests = [compare_paired(means("self_model", e), means(o, e)) for e, o in keys]
    for (e, o), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{e:<11}{o:<22}{mean(means('self_model', e)):>6.0f} vs {mean(means(o, e)):>6.0f}   "
              f"{t.mean_difference:>6.0f} [{t.low:.0f}, {t.high:.0f}]  p={p:.4f}")


def main() -> None:
    register()
    results = run_all(CONDITIONS, ALL_SCENARIOS, seeds=SEEDS)
    for e in GAMMAS:
        failing = tuple(s for environment, s, _ in FAILURES if environment == e)
        results.update(run_all({n: make(**c) for n, c in THRESHOLDS.items()}, failing, (e,), SEEDS))
    print_regret(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)
    print_premise(results)
    print_comparisons(results, "self_model", list(CONDITIONS)[1:], ALL_SCENARIOS, GAMMAS)
    print_margins(results)
    print_means(results)
    print("\n=== exploratory trials after warm-up, per run ===")
    for e in GAMMAS:
        for s in ALL_SCENARIOS:
            print(f"{e:<11}{s:<17}" + "  ".join(f"{c} {average(results[c, s, e], 'cold_start_trials'):.0f}" for c in CONDITIONS))
    print_secondary(results, CONDITIONS, ALL_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
