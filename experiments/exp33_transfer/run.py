"""Experiment 33 -- does any of it carry over to other domains?
(docs/phase10-transfer.md)

Experiments 21 to 32 took place in one family of simulated environments,
where the methods were also developed. Here they meet three domains built
to break what that family has in common: routing orders to trading venues
(heavy-tailed noise, constant drift, curved costs), choosing a route among
other travellers who learn too (change made by others, in reply to what
worked), and choosing which source to trust (right-or-wrong outcomes,
skills that fade and are revised).

Nothing was tuned for them. Every method has the settings it had at home.
`ScalingAdapter` puts states and outcomes on the home scale from the 60
random trials every method starts with. All models are linear in the
state, although no domain is.

The outside rival is discounted LinUCB, with its two settings chosen at
home (`calibration.py`), as the governors' were. `linucb_tuned_here` had
them chosen in the domain itself, on seeds the evaluation does not use.
No governor in this file had been run in any of the domains, for more
than a crash test whose results were not looked at, when this was written.

Hypotheses, fixed before evaluation, each judged in every domain:

H1. `per_action` has lower regret than `governor` (experiment 30).
H2. `self_model`, the per-action governor with the learned self-model
    adopted in experiment 32, has lower regret than `per_action`.
H3. `self_model` has lower regret than the calibrated reset.
H4. `self_model` has lower regret than `linucb_home`.
H5. `self_model` is not materially worse than `linucb_tuned_here` (upper
    95% limit of the difference under 10%).

H6. At home, over experiment 32's long lives, `self_model` has lower regret
    than `linucb_home`, in both environments. No earlier experiment had a
    rival from outside the project that explores.

A finding is said to transfer if it holds in at least two of the three
domains and is not significantly reversed in the third.

Secondary, no hypothesis: `learn_moves` with and without the self-model,
which the documentation suggests for worlds whose changes are unknown.

Seeds 0-23, first used here in these domains; at home, experiment 32's
900-923. 8000 trials each.

Run: PYTHONPATH=. python experiments/exp33_transfer/run.py
"""
from __future__ import annotations

import random
from multiprocessing import get_context
from statistics import mean

from environments.domains import DOMAINS
from environments.domains.interface import regret
from experiments.exp21_adaptive_model_revision.baselines import HardResetManager
from experiments.exp21_adaptive_model_revision.run import GAMMAS
from experiments.exp29_long_lived_self_model.run import PATTERNS, SHIFT, WARMUP, simulate as home_simulate
from experiments.exp30_per_action_governor.run import EVIDENCE, per_action
from experiments.exp33_transfer.linucb import DiscountedLinUCB, home_regret
from transintelligence.agents import RefittingModelManager
from transintelligence.domains.scaling import ScalingAdapter
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, LearnedSelfModel, ModelSpec, PerActionConfig, PerActionGovernor,
    RecordKeepingInvestigator,
)
from transintelligence.prediction import Transition
from transintelligence.world_models import FunctionalForm

N_TRIALS = 8000
SEEDS, HOME_SEEDS = tuple(range(24)), tuple(range(900, 924))
MARGIN = 0.10
FORM = FunctionalForm.LINEAR
HOME = (0.98, 0.25)                                    # discount, bonus: see calibration.py
TUNED_HERE = {"order_routing": (0.99, 0.5), "congestion": (0.995, 1.0), "sources": (0.99, 0.25)}

MANAGERS = {
    "never_adapts": lambda: RefittingModelManager(FORM),
    "reset": lambda: HardResetManager(FORM, burn_in=200, settle=40),
    "governor": lambda: AdaptiveModelGovernor([ModelSpec.of(FORM)], GovernorConfig(suspend_alpha=0.05, local_alpha=0.01)),
    "per_action": lambda: PerActionGovernor(FORM, PerActionConfig(evidence=EVIDENCE)),
    "learn_moves": lambda: PerActionGovernor(FORM, PerActionConfig(evidence=EVIDENCE, learn_moves=True)),
}
SELF_MODELS = {"self_model": "per_action", "self_model_learn_moves": "learn_moves"}
LINUCB = ("linucb_home", "linucb_tuned_here")
CONDITIONS = ("random", *MANAGERS, *SELF_MODELS, *LINUCB)


def simulate(condition: str, domain_name: str, seed: int, n_trials: int = N_TRIALS,
             linucb: tuple[float, float] | None = None) -> dict[str, float]:
    domain = DOMAINS[domain_name](n_trials, seed)
    actions, sign = domain.actions, domain.sign

    def utility(outcome: float) -> float:
        return sign * outcome

    bandit = models = investigator = adapter = None
    if condition in LINUCB:
        settings = linucb or (HOME if condition == "linucb_home" else TUNED_HERE[domain_name])
        bandit = DiscountedLinUCB(actions, *settings)
    elif condition != "random":
        models = MANAGERS[SELF_MODELS.get(condition, condition)]()
        if condition in SELF_MODELS:
            investigator = RecordKeepingInvestigator(LearnedSelfModel(SHIFT, 100), utility, n_trials)

    rng = random.Random(f"{seed}/policy")
    warm_up: list[tuple[float, str, float]] = []
    result = dict.fromkeys(("regret", "retries", "revisions"), 0.0)

    def learn(x: float, action: str, y: float, trial: int) -> None:
        if bandit is not None:
            bandit.observe(x, action, y)
        elif models is not None:
            update = models.observe(Transition(x, action, y, trial))
            if update is not None and update.changed:
                result["revisions"] += 1
                if investigator is not None:
                    investigator.revised(models, actions, trial)

    for trial in range(n_trials):
        raw, action = domain.state(trial), None
        if trial == WARMUP:
            adapter = ScalingAdapter.from_warm_up([s for s, _, _ in warm_up], [y for _, _, y in warm_up])
            for t, (s, a, y) in enumerate(warm_up):
                learn(adapter.state(s), a, adapter.outcome(y), t)
        if adapter is not None:
            x = adapter.state(raw)
            if bandit is not None:
                action = bandit.choose(x, lambda low, high: max(utility(low), utility(high)))
            elif models is not None and models.reliable() and len(models.known_actions()) == len(actions):
                if investigator is not None:
                    probe = investigator.propose(x, models, actions, trial)
                    if probe is not None:
                        action = probe.action
                        result["retries"] += 1
                if action is None:
                    action = max(actions, key=lambda a: utility(models.predict(x, a).mean))
        if action is None:
            action = rng.choice(actions)
        if trial >= WARMUP:
            result["regret"] += regret(domain, trial, action)
        y = domain.step(trial, action)
        if adapter is None:
            warm_up.append((raw, action, y))
        else:
            learn(x, action, adapter.outcome(y), trial)
    return result


def _job(job): return simulate(*job)


def _home_job(job) -> float:
    condition, pattern, environment, seed = job
    if condition == "linucb_home":
        return home_regret(HOME, pattern, environment, seed)
    return home_simulate(condition, pattern, environment, seed, make=per_action(learn_moves=False))["regret"]


def run_home(seeds=HOME_SEEDS, processes: int = 4) -> dict:
    jobs = [(c, p, e, s) for s in seeds for p in PATTERNS for e in GAMMAS for c in ("learned", "governor", "linucb_home")]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_home_job, jobs, chunksize=1)))


def print_home(out) -> None:
    print("\n=== H6: at home, regret over long lives ===")
    for e in GAMMAS:
        for p in (*PATTERNS, "mean"):
            def values(c):
                rows = [[out[c, q, e, s] for s in HOME_SEEDS] for q in (PATTERNS if p == "mean" else (p,))]
                return [mean(v) for v in zip(*rows)]
            ours, bandit = values("learned"), values("linucb_home")
            t = compare_paired(ours, bandit)
            print(f"{e:<11}{p:<10}self_model {mean(ours):>6.0f}   per_action {mean(values('governor')):>6.0f}   linucb_home {mean(bandit):>6.0f}   "
                  f"difference {t.mean_difference:.0f} [{t.low:.0f}, {t.high:.0f}] {t.mean_difference / mean(bandit):.1%}  p={t.p_value:.4f}")


def run_all(conditions=CONDITIONS, domains=tuple(DOMAINS), seeds=SEEDS, processes: int = 4) -> dict:
    jobs = [(c, d, s) for s in seeds for d in domains for c in conditions]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))


def main() -> None:
    out = run_all()

    def values(c, d, metric="regret"):
        return [out[c, d, s][metric] for s in SEEDS]

    print("regret [95% CI], in the domain's own units; as a share of random play's; retries; revisions")
    for d in DOMAINS:
        for c in CONDITIONS:
            v = values(c, d)
            low, high = mean_confidence_interval(v)
            print(f"{d:<15}{c:<24}{mean(v):>7.0f} {f'[{low:.0f}, {high:.0f}]':<17}{mean(v) / mean(values('random', d)):>6.1%}"
                  f"{mean(values(c, d, 'retries')):>7.0f}{mean(values(c, d, 'revisions')):>7.0f}")

    print("\n=== paired differences in regret (Holm over all lines) ===")
    pairs = [("H1", "per_action", "governor"), ("H2", "self_model", "per_action"), ("H3", "self_model", "reset"),
             ("H4", "self_model", "linucb_home"), ("H5", "self_model", "linucb_tuned_here"),
             ("--", "self_model", "never_adapts"), ("--", "governor", "reset"), ("--", "governor", "never_adapts"),
             ("--", "learn_moves", "per_action"), ("--", "self_model_learn_moves", "self_model"),
             ("--", "self_model_learn_moves", "linucb_home"), ("--", "linucb_home", "linucb_tuned_here")]
    keys = [(h, a, b, d) for h, a, b in pairs for d in DOMAINS]
    tests = [compare_paired(values(a, d), values(b, d)) for _, a, b, d in keys]
    for (h, a, b, d), t, p in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        base = mean(values(b, d))
        verdict = ("better" if t.mean_difference < 0 else "WORSE") if p < 0.05 else "inconclusive"
        print(f"{h}  {a:<23}- {b:<18}{d:<15}{t.mean_difference:>7.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<17}"
              f"{t.mean_difference / base:>7.1%}  upper {t.high / base:>7.1%}  p={p:.4f}  {verdict}")
    print_home(run_home())


if __name__ == "__main__":
    main()
