"""Experiment 31 -- can the per-action governor learn how its world
changes? (docs/adaptive-model-governance.md)

Experiment 30's governor assumes that a change moves an action's effect by
a constant, and keeps old data shifted by that amount. The assumption
helped where it was true and cost 50% more regret in linear worlds where
it was not. With `learn_moves` the governor starts undecided, judges each
change afterwards from its outcomes, and trusts shifted data according to
that record, which is pooled over actions.

Worlds, all with about 40 changes in 8000 trials: every change a constant
move; every change a tilt (the action's response to the state changes);
and, new here, each change either with equal chance.

Hypotheses, fixed before running on the evaluation seeds. "Not materially
worse" means the upper 95% limit of the difference is under 10%.

H1. In tilted worlds `learns` has lower regret than `always_shift`.
H2. In moving worlds it is not materially worse than `always_shift`.
H3. In mixed worlds it is not materially worse than either fixed rule.
H4. Averaged over the three kinds of world it has lower regret than each
    fixed rule.
H5. Over the 12 earlier scenarios (1600 trials) it is not materially
    worse than `always_shift`.

Each is judged in both environments. It becomes the default if H2 and H5
hold in both and H4 holds against `always_shift` in at least one.

Developed on seeds 1000-1007 (long worlds: 1000-1001). No numeric setting
was tuned, but the likelihood ratio was corrected once after the short
scenarios showed that it could only count against a move when outcomes
were few or noisy. Evaluation: seeds 800-823 (long), 800-829 (short).

Run: PYTHONPATH=. python experiments/exp31_learning_how_worlds_change/run.py
"""
from __future__ import annotations

from multiprocessing import get_context
from statistics import mean

from experiments.exp21_adaptive_model_revision.run import GAMMAS, print_comparisons, print_regret, run_all
from experiments.exp28_self_model.run import ALL_SCENARIOS, register
from experiments.exp29_long_lived_self_model.run import PATTERNS, simulate
from experiments.exp30_per_action_governor.run import per_action
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval

LONG_SEEDS, SEEDS = tuple(range(800, 824)), tuple(range(800, 830))
MARGIN = 0.10
WORLDS = {"moves": 0.0, "mixed": 0.5, "tilts": 1.0}
CONDITIONS = {
    "learns": per_action(learn_moves=True),
    "always_shift": per_action(learn_moves=False),
    "never_shift": per_action(learn_moves=False, keep_shifted=False),
}


def _long(job) -> dict[str, float]:
    condition, world, pattern, environment, seed = job
    built = []

    def make(form):
        built.append(CONDITIONS[condition](form))
        return built[0]

    result = simulate(condition, pattern, environment, seed, tilts=WORLDS[world], make=make)
    return {**result, "belief": built[0].move_probability()}


def run_long(seeds=LONG_SEEDS, processes: int = 4) -> dict:
    jobs = [(c, w, p, e, s) for s in seeds for w in WORLDS for p in PATTERNS for e in GAMMAS for c in CONDITIONS]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_long, jobs, chunksize=1)))


def main() -> None:
    out = run_long()

    def values(c, w, p, e, metric="regret"):
        if w == "every":
            return [mean(v) for v in zip(*(values(c, x, p, e, metric) for x in WORLDS))]
        if p == "mean":
            return [mean(v) for v in zip(*(values(c, w, q, e, metric) for q in PATTERNS))]
        return [out[c, w, p, e, s][metric] for s in LONG_SEEDS]

    print("=== long-lived worlds: regret [95% CI]; revisions; final belief that a change is a move ===")
    for w in (*WORLDS, "every"):
        for e in GAMMAS:
            for p in (*PATTERNS, "mean") if w != "every" else ("mean",):
                for c in CONDITIONS:
                    v = values(c, w, p, e)
                    low, high = mean_confidence_interval(v)
                    print(f"{w:<7}{e:<11}{p:<10}{c:<14}{mean(v):>7.0f} {f'[{low:.0f}, {high:.0f}]':<16}"
                          f"{mean(values(c, w, p, e, 'revisions')):>5.0f}{mean(values(c, w, p, e, 'belief')):>6.2f}")

    print("\n=== H1-H4: learns minus each fixed rule (Holm over all lines) ===")
    keys = [(o, w, e, p) for o in ("always_shift", "never_shift") for w in ("every", *WORLDS) for e in GAMMAS
            for p in (("mean", *PATTERNS) if w != "every" else ("mean",))]
    tests = [compare_paired(values("learns", w, p, e), values(o, w, p, e)) for o, w, e, p in keys]
    for (o, w, e, p), t, adjusted in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        base = mean(values(o, w, p, e))
        print(f"{o:<14}{w:<7}{e:<11}{p:<10}{t.mean_difference:>7.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<16}"
              f"{t.mean_difference / base:>7.1%}  upper {t.high / base:>7.1%}  p={adjusted:.4f}")

    register()
    short = run_all(CONDITIONS, ALL_SCENARIOS, seeds=SEEDS)
    print("\n=== the earlier scenarios ===")
    print_regret(short, CONDITIONS, ALL_SCENARIOS, GAMMAS)
    print("\n=== H5: mean regret over the scenarios, learns minus each fixed rule ===")
    for e in GAMMAS:
        means = {c: [mean(r["regret"] for r in seed) for seed in zip(*(short[c, s, e] for s in ALL_SCENARIOS))] for c in CONDITIONS}
        for o in ("always_shift", "never_shift"):
            t, base = compare_paired(means["learns"], means[o]), mean(means[o])
            print(f"{e:<11}{o:<14}{mean(means['learns']):.0f} vs {base:.0f}: {t.mean_difference:.0f} [{t.low:.0f}, {t.high:.0f}]  "
                  f"{t.mean_difference / base:.1%}, upper {t.high / base:.1%}  p={t.p_value:.4f}")
    print_comparisons(short, "learns", ("always_shift", "never_shift"), ALL_SCENARIOS, GAMMAS)


if __name__ == "__main__":
    main()
