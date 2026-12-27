"""Experiment 29 -- can an agent that lives through many changes learn a
useful self-model from its own record? (docs/phase9-self-model.md)

Experiment 28's self-model had fixed assumptions, and its runs had too few
changes to learn from. Here a run has 8000 trials and about 40 changes,
and which actions change follows a pattern the agent is not told.
`learned` keeps a record, per action, of how often answers carried over a
change had failed, by how much, and how long its models lasted.

Two bounds, neither available to a real agent, show what could be gained:

- `true_errors`: the same decision rule, told the size of every answer's
  actual error and when the next change comes. Perfect self-knowledge.
- `told_changes`: no governor and no self-model. It is told which actions
  changed and when, forgets exactly those and tries each four times.

Hypotheses, fixed before running on the evaluation seeds:

H1. `learned` has lower mean regret than `fixed`, the same self-model
    without a record.
H2. `learned` has lower mean regret than `recheck`, one retry of every
    action after each revision.
H3. Self-knowledge is not what limits this agent: `true_errors` does not
    beat `recheck` either, while `told_changes` has less than half the
    regret of the governor alone.

The calibration seeds (1000-1011) point against H1 and H2, and for H3.
This run is to confirm or refute that on unseen seeds, 600-615. Settings
(one retry; assumed lifetime 200 for `fixed`, 100 for `learned`) had the
lowest regret summed over environments on the calibration seeds.

Run: PYTHONPATH=. python experiments/exp29_long_lived_self_model/run.py
"""
from __future__ import annotations

import random
from bisect import bisect_right
from multiprocessing import get_context
from statistics import mean

from environments.transworld import NUDGES, LongLivedEnv
from experiments.exp21_adaptive_model_revision.run import GAMMAS, WARMUP, form_for
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import (
    AdaptiveModelGovernor, GovernorConfig, LearnedSelfModel, ModelSpec, RecheckInvestigator, RecordKeepingInvestigator,
    SelfAssessment, SelfModel, SelfModelInvestigator,
)
from transintelligence.prediction import Prediction, Transition
from transintelligence.world_models import ProbabilisticDynamicsModel

ACTIONS = tuple(NUDGES)
N_TRIALS = 8000
SEEDS = tuple(range(600, 616))
SHIFT = 2.0
A_PAIR, ANOTHER_PAIR = ("large_down", "small_up"), ("small_down", "large_up")
PATTERNS = {
    "all": lambda i, n, rng: ACTIONS,
    "same_two": lambda i, n, rng: A_PAIR,
    "any_one": lambda i, n, rng: [rng.choice(ACTIONS)],
    "handover": lambda i, n, rng: A_PAIR if i < n // 2 else ANOTHER_PAIR,  # the record misleads after half-time
}


def utility(x: float) -> float:
    return -x * x


class TrueErrors(SelfModelInvestigator):
    """Upper bound: reads its answers' errors off the environment."""

    def __init__(self, env: LongLivedEnv) -> None:
        super().__init__(SelfModel(1.0), utility, N_TRIALS)
        self.env, self.time = env, 0
        self.self_model.horizon = self._until_next_change

    def _until_next_change(self, time: int, total_steps: int) -> float:
        points = self.env.schedule.change_points
        i = bisect_right(points, time)
        return (points[i] if i < len(points) else total_steps) - time

    def _propose(self, state, models, actions, time):
        self.time = time
        return super()._propose(state, models, actions, time)

    def assess(self, models):
        errors = {a: models.predict(0.0, a).mean - self.env.expected_next(self.time, 0.0, a) for a in ACTIONS}
        # Certainly wrong, by exactly this much; stated uncertainty is ignored.
        return {a: SelfAssessment(True, 0, 1.0, e * e, 10 ** 9) for a, e in errors.items()}


class ToldChanges:
    """Upper bound: a separate model per action, restarted when told."""

    revised = False

    def __init__(self, env: LongLivedEnv, form, retries: int = 4) -> None:
        self.env, self.form, self.retries = env, form, retries
        self.data = {a: [] for a in ACTIONS}
        self.models: dict = {}
        self.due = dict.fromkeys(ACTIONS, 0)

    def start(self, trial: int) -> None:
        points = self.env.schedule.change_points
        i = bisect_right(points, trial) - 1
        if i >= 0 and points[i] == trial:
            for a in self.env.changed[i]:
                self.data[a], self.due[a] = [], self.retries

    def retry(self, rng: random.Random):
        due = [a for a in ACTIONS if self.due[a] > 0]
        return rng.choice(due) if due else None

    def known_actions(self): return set(self.models)
    def reliable(self): return True
    def predict(self, state, action) -> Prediction: return self.models[action].predict_distribution(state, action)

    def observe(self, t: Transition):
        data = self.data[t.action]
        data.append(t)
        self.due[t.action] -= 1
        if len(data) < 60 or len(data) % 10 == 0:
            model = ProbabilisticDynamicsModel.fit(data, self.form)
            if model is not None:
                self.models[t.action] = model


INVESTIGATORS = {
    "governor": lambda env: None,
    "recheck": lambda env: RecheckInvestigator(1),
    "fixed": lambda env: RecordKeepingInvestigator(
        LearnedSelfModel(SHIFT, 200, learn_which=False, learn_size=False, learn_lifetime=False), utility, N_TRIALS),
    "learned": lambda env: RecordKeepingInvestigator(LearnedSelfModel(SHIFT, 100), utility, N_TRIALS),
    "true_errors": TrueErrors,
}
CONDITIONS = (*INVESTIGATORS, "told_changes")


def simulate(condition: str, pattern: str, environment: str, seed: int, n_trials: int = N_TRIALS,
             tilts: float = 0.0, make=None) -> dict[str, float]:
    """`tilts` and `make`, a model manager given a functional form, are for experiments 30 to 32."""
    gamma = GAMMAS[environment]
    env, form = LongLivedEnv(PATTERNS[pattern], n_trials, seed, gamma, tilts=tilts), form_for(gamma)
    told = condition == "told_changes"
    models = make(form) if make else ToldChanges(env, form) if told else AdaptiveModelGovernor(
        [ModelSpec.of(form)], GovernorConfig(suspend_alpha=0.05, local_alpha=0.01))
    investigator = None if told or make and condition not in INVESTIGATORS else INVESTIGATORS[condition](env)
    rng = random.Random(f"{seed}/policy")
    points, answered = env.schedule.change_points, set()
    result = dict.fromkeys(("regret", "first_half", "late_regret", "retries", "revisions"), 0.0)
    for trial in range(n_trials):
        state, action = env.states[trial], None
        if told:
            models.start(trial)
        if trial < WARMUP or not models.reliable() or len(models.known_actions()) < len(ACTIONS):
            action = rng.choice(ACTIONS)
        elif told:
            action = models.retry(rng)
        elif investigator is not None:
            probe = investigator.propose(state, models, ACTIONS, trial)
            action = probe.action if probe is not None else None
            result["retries"] += probe is not None
        if action is None:
            action = max(ACTIONS, key=lambda a: utility(models.predict(state, a).mean))
        changes = bisect_right(points, trial)
        if trial >= WARMUP:
            regret = env.regret(trial, action)
            result["regret"] += regret
            result["first_half"] += regret * (trial < n_trials // 2)
            result["late_regret"] += regret * (changes > 0 and trial - points[changes - 1] >= 50)
        update = models.observe(Transition(state, action, env.outcome(trial, action), trial))
        if update is not None and update.changed:
            result["revisions"] += 1
            answered.add(changes)
            if investigator is not None:
                investigator.revised(models, ACTIONS, trial)
    result["answered"] = len(answered - {0}) / len(points)
    return result


def _job(job): return simulate(*job)


def run_all(conditions=CONDITIONS, seeds=SEEDS, processes: int = 4) -> dict:
    jobs = [(c, p, e, s) for s in seeds for e in GAMMAS for p in PATTERNS for c in conditions]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))


def main() -> None:
    out = run_all()

    def values(condition, pattern, environment, metric="regret"):
        if pattern == "mean":
            return [mean(v) for v in zip(*(values(condition, p, environment, metric) for p in PATTERNS))]
        return [out[condition, pattern, environment, s][metric] for s in SEEDS]

    print("regret [95% CI]; first half; share of regret 50 or more trials after a change; retries; revisions; changes answered")
    for e in GAMMAS:
        for p in (*PATTERNS, "mean"):
            for c in CONDITIONS:
                regret = values(c, p, e)
                low, high = mean_confidence_interval(regret)
                row = {m: mean(values(c, p, e, m)) for m in ("first_half", "late_regret", "retries", "revisions", "answered")}
                print(f"{e:<11}{p:<10}{c:<14}{mean(regret):>7.0f} {f'[{low:.0f}, {high:.0f}]':<16}{row['first_half']:>7.0f}"
                      f"{row['late_regret'] / mean(regret):>7.0%}{row['retries']:>7.0f}{row['revisions']:>6.0f}{row['answered']:>7.0%}")

    print("\n=== H1-H3: paired differences in regret (Holm over all lines) ===")
    pairs = (("learned", "fixed"), ("learned", "recheck"), ("learned", "governor"), ("recheck", "governor"),
             ("true_errors", "recheck"), ("told_changes", "governor"))
    keys = [(a, b, e, p) for a, b in pairs for e in GAMMAS for p in ("mean", *PATTERNS)]
    tests = [compare_paired(values(a, p, e), values(b, p, e)) for a, b, e, p in keys]
    for (a, b, e, p), t, adjusted in zip(keys, tests, holm_adjust([t.p_value for t in tests])):
        base = mean(values(b, p, e))
        print(f"{a:<13}- {b:<10}{e:<11}{p:<10}{t.mean_difference:>8.0f} {f'[{t.low:.0f}, {t.high:.0f}]':<19}"
              f"{t.mean_difference / base:>7.1%}  p={adjusted:.4f}")


if __name__ == "__main__":
    main()
