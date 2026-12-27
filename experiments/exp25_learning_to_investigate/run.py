"""Experiment 25 -- does learning how the world changes stop an agent
from overpaying to watch it? (docs/adaptive-model-governance.md)

Experiment 22's value-of-information policy (`voi`) assumed how often and
how much things change, and paid steadily to watch a world that was not
changing. `learn` replaces the assumptions by estimates, and lets a
reassuring probe of one action reassure it about others to the extent
that changes have been shared so far. Setting and total loss are
experiment 22's. A new scenario changes one action only, where assuming
that actions move together would be wrong.

Hypotheses, fixed before running on the evaluation seeds:

H1. With no change or a mild one, `learn` has lower total loss than `voi`.
H2. After larger changes (severe, recurring, single action) it is not
    materially worse than `voi`: the upper end of the 95% interval of the
    difference is below 10% of `voi`'s loss.
H3. Averaged over all scenarios it has lower loss than every other policy.

Not expected: beating `never` when nothing changes. Not looking is then
optimal, but no agent can know that in advance.

Every policy's one setting is tuned over all five scenarios on seeds
1000-1007 (`calibrate`). Evaluation uses seeds 200-219, unseen so far.
All policies use experiment 22's governor, with its old suspension rule.

Run: PYTHONPATH=. python experiments/exp25_learning_to_investigate/run.py
"""
from __future__ import annotations

from statistics import mean

from environments.transworld import RegimeSchedule
from experiments.exp22_active_model_investigation.run import (
    CALIBRATION_SEEDS, EXP21_SCENARIOS, FAMILIES, GAMMAS, N_TRIALS, PRICE, average, run_jobs, utility,
)
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import LearningInvestigator

SEEDS = tuple(range(200, 220))
CHANGED_ACTION = "large_down"
SCENARIOS = ("stationary", "abrupt_mild", "abrupt_severe", "recurring", "single_action")
QUIET, CHANGING = SCENARIOS[:2], SCENARIOS[2:]
POLICIES = ("never", "random", "periodic", "uncertainty", "voi", "learn")
INITIAL_SHIFT = 1.0  # the size `voi` assumes


class FixedRate(LearningInvestigator):
    """Ablation: keeps the initial rate."""

    def _advance(self, time):
        super()._advance(time)
        self.hazard = self.initial_hazard


class FixedSize(LearningInvestigator):
    """Ablation: keeps the initial size of change."""

    def revised(self, models, actions, time):
        super().revised(models, actions, time)
        self.shift_sigma = self.initial_shift


class NeverShared(LearningInvestigator):
    """Ablation: treats every change as confined to one action."""

    def _advance(self, time):
        self.shared = 0.0
        super()._advance(time)


class AlwaysShared(LearningInvestigator):
    """Ablation: treats every change as common to all actions."""

    def _advance(self, time):
        self.shared = 1.0
        super()._advance(time)


ABLATIONS = {"fixed_rate": FixedRate, "fixed_size": FixedSize, "never_shared": NeverShared, "always_shared": AlwaysShared}


def _factory(cls):
    return lambda setting, price, seed: cls(price, utility, setting, INITIAL_SHIFT, N_TRIALS)


def register() -> None:
    EXP21_SCENARIOS["single_action"] = (RegimeSchedule(
        "single_action", lambda t: 1.0 if t < 600 else -1.0, (600,), affected=frozenset({CHANGED_ACTION})), {})
    rates = (1 / 4000, 1 / 2000, 1 / 1000, 1 / 500, 1 / 250)
    for name, cls in {"learn": LearningInvestigator, **ABLATIONS}.items():
        FAMILIES[name] = (rates, _factory(cls))


def calibrate(environment: str) -> dict[str, float]:
    values = {p: FAMILIES[p][0] for p in POLICIES}
    out = run_jobs([(p, v, s, environment, PRICE, seed) for p in POLICIES for v in values[p]
                    for s in SCENARIOS for seed in CALIBRATION_SEEDS])
    chosen = {}
    print(f"\ncalibration, {environment}: mean total loss by setting")
    for p in POLICIES:
        losses = {v: mean(out[p, v, s, environment, PRICE, seed]["loss"] for s in SCENARIOS for seed in CALIBRATION_SEEDS)
                  for v in values[p]}
        chosen[p] = min(losses, key=losses.get)
        print(f"  {p:<12}" + "  ".join(f"{v:.4g}: {x:.0f}" for v, x in losses.items()) + f"   -> {chosen[p]:.4g}")
    return chosen


def report(title, reference, others, environments, loss) -> None:
    keys = [(o, e, s) for o in others for e in environments for s in (*SCENARIOS, "mean")]
    tests = [compare_paired(loss(reference, e, s), loss(o, e, s)) for o, e, s in keys]
    print(f"\n=== {title}: {reference} minus each other, total loss (Holm over all lines) ===")
    for (o, e, s), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        verdict = "inconclusive" if p > 0.05 else ("better" if t.mean_difference < 0 else "WORSE")
        print(f"{o:<15}{e:<11}{s:<15}{t.mean_difference:>9.0f}  {f'[{t.low:.0f}, {t.high:.0f}]':<18}p={p:.4f}  {verdict}")


def main() -> None:
    register()
    settings = {}
    for e in GAMMAS:
        chosen = calibrate(e)
        settings.update({(p, e): v for p, v in chosen.items()})
        settings.update({(a, e): chosen["learn"] for a in ABLATIONS})
    everyone = (*POLICIES, *ABLATIONS)
    out = run_jobs([(p, settings[p, e], s, e, PRICE, seed) for p in everyone for e in GAMMAS for s in SCENARIOS
                    for seed in SEEDS])

    def rows(policy, environment, scenario):
        return [out[policy, settings[policy, environment], scenario, environment, PRICE, seed] for seed in SEEDS]

    def loss(policy, environment, scenario):
        if scenario == "mean":
            return [mean(x) for x in zip(*(loss(policy, environment, s) for s in SCENARIOS))]
        return [r["loss"] for r in rows(policy, environment, scenario)]

    for e in GAMMAS:
        print(f"\n=== {e}: total loss [95% CI], regret, probes, share of runs revised after the change, trials to it ===")
        for s in (*SCENARIOS, "mean"):
            for p in everyone:
                low, high = mean_confidence_interval(loss(p, e, s))
                line = f"{s:<15}{p:<15}{mean(loss(p, e, s)):>8.0f} {f'[{low:.0f}, {high:.0f}]':<16}"
                if s != "mean":
                    line += "".join(f"{average(rows(p, e, s), m):>9.{d}f}" for m, d in (
                        ("regret", 0), ("probes", 0), ("identified", 2), ("time_to_identify", 0)))
                print(line)
    report("policies", "learn", [p for p in POLICIES if p != "learn"], GAMMAS, loss)
    print("\n=== H2: is learn within 10% of voi after larger changes? ===")
    for e in GAMMAS:
        for s in CHANGING:
            t, base = compare_paired(loss("learn", e, s), loss("voi", e, s)), mean(loss("voi", e, s))
            print(f"{e:<11}{s:<15}difference {t.mean_difference / base:>7.1%}   upper limit {t.high / base:>7.1%}   "
                  f"{'within' if t.high < 0.1 * base else 'NOT SHOWN'}")
    report("ablation", "learn", ABLATIONS, GAMMAS, loss)


if __name__ == "__main__":
    main()
