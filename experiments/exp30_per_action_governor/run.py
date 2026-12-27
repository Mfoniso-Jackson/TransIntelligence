"""Experiment 30 -- does detecting and revising each action separately
remove the governor's main limit? (docs/adaptive-model-governance.md)

Experiment 29 found that when changes are frequent the governor answers
only 56-63% of them in time, and that a learner told what changed had
60-73% less regret. `PerActionGovernor` gives each action its own model,
evidence and revisions. After a change it corrects the old answer by the
shift it has seen, instead of starting again.

That correction matches how every environment here has changed so far: an
action's effect moves by a constant. So two checks guard against having
built in the answer:

- `no_shift`: the same governor without the correction. It relearns a
  changed action from new outcomes only.
- *tilted* worlds, new here, in which a change alters how an action's
  outcome depends on the state. The errors differ in sign from state to
  state, and no constant corrects them.

Hypotheses, fixed before running on the evaluation seeds:

H1. In experiment 21-27's scenarios (1600 trials) the per-action governor
    has lower mean regret than the present one, in both environments.
H2. In long-lived worlds it closes at least half of the gap between the
    present governor and `told_changes`: the whole 95% interval of its
    difference from the midpoint is below zero, in both environments.
H3. It has lower mean regret than the present governor in tilted worlds.
H4. `no_shift` has lower mean regret than the present governor in
    long-lived worlds, so separate revision helps without the assumption.
H5. The three standing failures are fixed: regret is not materially above
    (upper limit under 10%) never adapting under mild linear change, and
    the calibrated reset under high nonlinear noise.

Expected cost, from the calibration seeds: more false revisions, and more
regret, in a burst of noise.

The per-action governor was developed on seeds 1000-1005 and its two
settings chosen on 1000-1007 (`calibration.py`). The criterion there
favours evidence 6 over 10 by 4%. 10 is used all the same, because at 6
there were 18 to 42 false revisions in a burst of noise, against about 3. Evaluation uses seeds
700-729 (short) and 700-715 (long), unseen so far.

Run: PYTHONPATH=. python experiments/exp30_per_action_governor/run.py
"""
from __future__ import annotations

from multiprocessing import get_context
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import (
    CONDITIONS as EXP21_CONDITIONS, GAMMAS, average, print_comparisons, print_regret, print_secondary, run_all,
)
from experiments.exp28_self_model.run import ALL_SCENARIOS, FAILURES, make as present_governor, register
from experiments.exp29_long_lived_self_model.run import PATTERNS, simulate
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import PerActionConfig, PerActionGovernor, RecheckInvestigator

SEEDS, LONG_SEEDS = tuple(range(700, 730)), tuple(range(700, 716))
EVIDENCE, CHECKS, MARGIN = 10.0, 0, 0.10
WORLDS = {"moves": False, "tilts": True}


def per_action(evidence: float = EVIDENCE, checks: int = CHECKS, **config):
    def make(form, schedule=None):
        models = PerActionGovernor(form, PerActionConfig(evidence=evidence, **config))
        models.investigator = RecheckInvestigator(checks) if checks else None
        return models
    return make


SHORT = {
    "per_action": per_action(),
    "governor": present_governor(),
    "no_shift": per_action(keep_shifted=False),
    "A_never_adapts": EXP21_CONDITIONS["A_never_adapts"],
    "C_cusum_recalibrated": EXP21_CONDITIONS["C_cusum_recalibrated"],
}
LONG = ("per_action", "governor", "no_shift", "told_changes")
_LONG_MAKERS = {"per_action": per_action(), "no_shift": per_action(keep_shifted=False)}


def _long(job) -> dict[str, float]:
    condition, world, pattern, environment, seed = job
    return simulate(condition, pattern, environment, seed, tilts=WORLDS[world], make=_LONG_MAKERS.get(condition))


def run_long(conditions=LONG, seeds=LONG_SEEDS, processes: int = 4) -> dict:
    jobs = [(c, w, p, e, s) for s in seeds for w in WORLDS for p in PATTERNS for e in GAMMAS for c in conditions]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_long, jobs, chunksize=1)))


def print_short(results) -> None:
    print_regret(results, SHORT, ALL_SCENARIOS, GAMMAS)
    print("\n=== H1: mean regret over all scenarios, per_action minus each other ===")

    def means(c, e):
        return [mean(r["regret"] for r in seed) for seed in zip(*(results[c, s, e] for s in ALL_SCENARIOS))]

    keys = [(e, o) for e in GAMMAS for o in list(SHORT)[1:]]
    tests = [compare_paired(means("per_action", e), means(o, e)) for e, o in keys]
    for (e, o), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{e:<11}{o:<22}{mean(means('per_action', e)):>6.0f} vs {mean(means(o, e)):>6.0f}   "
              f"{t.mean_difference:>6.0f} [{t.low:.0f}, {t.high:.0f}]  p={p:.4f}")
    print(f"\n=== H5: is per_action within {MARGIN:.0%} of the method that won there? ===")
    for e, s, winner in FAILURES:
        new, old = ([r["regret"] for r in results[c, s, e]] for c in ("per_action", winner))
        t, base = compare_paired(new, old), mean(old)
        print(f"{e:<11}{s:<14}{mean(new):.0f} vs {base:.0f} ({winner}): {t.mean_difference / base:.1%}, "
              f"upper limit {t.high / base:.1%}   {'within' if t.high < MARGIN * base else 'NOT SHOWN'}")
    print_comparisons(results, "per_action", list(SHORT)[1:], ALL_SCENARIOS, GAMMAS)
    print_secondary(results, SHORT, ALL_SCENARIOS, GAMMAS)


def print_long(out) -> None:
    def values(c, w, p, e, metric="regret"):
        if p == "mean":
            return [mean(v) for v in zip(*(values(c, w, q, e, metric) for q in PATTERNS))]
        return [out[c, w, p, e, s][metric] for s in LONG_SEEDS]

    print("\n=== long-lived worlds: regret [95% CI]; share 50 or more trials after a change; revisions ===")
    for w in WORLDS:
        for e in GAMMAS:
            for p in (*PATTERNS, "mean"):
                for c in LONG:
                    v = values(c, w, p, e)
                    low, high = mean_confidence_interval(v)
                    print(f"{w:<7}{e:<11}{p:<10}{c:<14}{mean(v):>7.0f} {f'[{low:.0f}, {high:.0f}]':<16}"
                          f"{mean(values(c, w, p, e, 'late_regret')) / mean(v):>5.0%}{mean(values(c, w, p, e, 'revisions')):>6.0f}")
    print("\n=== H2: per_action minus the midpoint of governor and told_changes (moves) ===")
    for e in GAMMAS:
        ours, theirs, told = (values(c, "moves", "mean", e) for c in ("per_action", "governor", "told_changes"))
        t = compare_paired(ours, [(a + b) / 2 for a, b in zip(theirs, told)])
        closed = (mean(theirs) - mean(ours)) / (mean(theirs) - mean(told))
        print(f"{e:<11}{t.mean_difference:.0f} [{t.low:.0f}, {t.high:.0f}]   share of the gap closed: {closed:.0%}")
    print("\n=== H3, H4: paired differences in regret (Holm over all lines) ===")
    pairs = (("per_action", "governor"), ("no_shift", "governor"), ("per_action", "no_shift"), ("per_action", "told_changes"))
    keys = [(a, b, w, e, p) for a, b in pairs for w in WORLDS for e in GAMMAS for p in ("mean", *PATTERNS)]
    tests = [compare_paired(values(a, w, p, e), values(b, w, p, e)) for a, b, w, e, p in keys]
    for (a, b, w, e, p), t, adjusted in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{a:<11}- {b:<13}{w:<7}{e:<11}{p:<10}{t.mean_difference:>8.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<18}"
              f"{t.mean_difference / mean(values(b, w, p, e)):>7.0%}  p={adjusted:.4f}")


def main() -> None:
    register()
    print_short(run_all(SHORT, ALL_SCENARIOS, seeds=SEEDS))
    print_long(run_long())


if __name__ == "__main__":
    main()
