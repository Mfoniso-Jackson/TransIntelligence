"""Experiment 33, afterwards: why did discounted LinUCB win?

Exploratory. Written after the evaluation was seen, on eight development
seeds, with no tests of significance. It suggests hypotheses for
experiment 34 and confirms none.

Run: PYTHONPATH=. python experiments/exp33_transfer/diagnosis.py
"""
from __future__ import annotations

from multiprocessing import get_context
from statistics import mean

from environments.domains import DOMAINS
from experiments.exp33_transfer import run
from experiments.exp33_transfer.linucb import DiscountedLinUCB
from transintelligence.agents import RefittingModelManager
from transintelligence.meta_intelligence import PerActionConfig, PerActionGovernor

SEEDS = range(1000, 1008)


class FadesOnlyWhatIsTried(DiscountedLinUCB):
    """An action's old outcomes fade only when that action is tried again."""

    def observe(self, x, action, y):
        others = {a: list(s) for a, s in self.sums.items() if a != action}
        super().observe(x, action, y)
        self.sums.update(others)


def per_action(**config):
    return lambda: PerActionGovernor(run.FORM, PerActionConfig(**{"evidence": run.EVIDENCE, **config}))


run.MANAGERS.update({f"window {n}": lambda n=n: RefittingModelManager(run.FORM, window=n) for n in (200, 400, 800)})
run.MANAGERS.update({"per_action, evidence 20": per_action(evidence=20.0),
                     "per_action, last 100": per_action(max_samples=100),
                     "per_action, last 50": per_action(max_samples=50)})
run.SELF_MODELS.update({"self_model, last 100": "per_action, last 100", "self_model, last 50": "per_action, last 50"})
PROJECT = ("never_adapts", "reset", "window 200", "window 400", "window 800", "per_action", "per_action, evidence 20",
           "per_action, last 100", "per_action, last 50", "self_model", "self_model, last 100", "self_model, last 50")
BANDITS = {  # class, (discount, bonus)
    "no fading, no bonus": (DiscountedLinUCB, (1.0, 0.0)), "no fading, bonus 1": (DiscountedLinUCB, (1.0, 1.0)),
    "fading, no bonus": (DiscountedLinUCB, (0.99, 0.0)), "fading, bonus 0.5": (DiscountedLinUCB, (0.99, 0.5)),
    "own fading .99, no bonus": (FadesOnlyWhatIsTried, (0.99, 0.0)),
    "own fading .98, no bonus": (FadesOnlyWhatIsTried, (0.98, 0.0)),
    "own fading .95, no bonus": (FadesOnlyWhatIsTried, (0.95, 0.0)),
    "own fading .98, bonus 1": (FadesOnlyWhatIsTried, (0.98, 1.0)),
    "own fading .98, bonus 2": (FadesOnlyWhatIsTried, (0.98, 2.0)),
}


def one(job):
    name, domain, seed = job
    if name not in BANDITS:
        return run.simulate(name, domain, seed)["regret"]
    run.DiscountedLinUCB, settings = BANDITS[name]
    return run.simulate("linucb_home", domain, seed, linucb=settings)["regret"]


def main() -> None:
    names = (*PROJECT, *BANDITS)
    jobs = [(n, d, s) for s in SEEDS for d in DOMAINS for n in names]
    with get_context("fork").Pool() as pool:
        out = dict(zip(jobs, pool.map(one, jobs, 1)))
    print("mean regret, seeds 1000-1007".ljust(30), *(d.rjust(14) for d in DOMAINS))
    for n in names:
        print(n.ljust(30), *(f"{mean(out[n, d, s] for s in SEEDS):14.0f}" for d in DOMAINS))


if __name__ == "__main__":
    main()
