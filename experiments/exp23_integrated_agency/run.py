"""Experiment 23 -- does the assembled architecture work, and do its
parts help each other? (docs/adaptive-model-governance.md)

One `AdaptiveAgent` runs in `IntegratedWorld`: it must work out which of
three watched entities drives the tank it controls, learn what its
actions do, notice when that reverses (every 400 steps) and when the
driver changes (step 1000), and recover old models when a regime
returns. Readings are noisy and sometimes missing.

A 2x2 design switches two capabilities independently:

- structure: infer the hidden driver by partial correlation (the
  existing causal primitives), hold it as a revisable `Belief`, and use
  it when encoding the state.
- governance: the Phase 8 governor, instead of Phase 7's plain learner.

Hypotheses, fixed before running on the evaluation seeds:

H1. Each capability alone lowers regret.
H2. They interact: knowing the structure removes unexplained variance
    from the residuals, so governance gains more with it than without.

`told_structure` replaces inference with the truth, to bound what better
inference could add. Zero regret is a perfect controller.

Run: PYTHONPATH=. python experiments/exp23_integrated_agency/run.py
"""
from __future__ import annotations

import random
from multiprocessing import get_context
from statistics import mean
from typing import Any, Sequence

from environments.transworld import NUDGES, SOURCES, IntegratedWorld
from transintelligence.agents import (
    ActionValidator, AdaptiveAgent, Decision, Finding, GuardedExecutor, ReasoningContext, RefittingModelManager,
)
from transintelligence.core.events import EventStore
from transintelligence.core.relationships import Relationship
from transintelligence.core.states import State
from transintelligence.epistemic import Confidence, CounterEvidence, Evidence, Source
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval
from transintelligence.meta_intelligence import AdaptiveModelGovernor, BeliefMonitor, GovernorConfig, ModelStatus, RevisionAction
from transintelligence.reasoning.causal import fisher_z_independence_test, ordinary_least_squares, partial_correlation

N_STEPS = 1600
SEEDS = tuple(range(20))
WINDOW = 150  # steps of evidence per structural inference; windows do not overlap
ALPHA = 0.001


class DriverInference:
    """A `ReasoningComponent`: which entity influences the tank?

    Tests each source against the next tank level, conditioning on the
    current level, the action taken and the other sources. Each window
    adds evidence for or against one belief per source; only the last
    two windows count, because the driver can change."""

    name = "driver_inference"

    def __init__(self) -> None:
        self.beliefs = BeliefMonitor(recent=2)
        self.weights: dict[str, float] = {}
        self.source = Source("partial correlation on own observations", reliability=1.0)
        self.timeline: list[tuple[int, str | None]] = []
        for s in SOURCES:
            self.beliefs.form(s, f"{s} drives the tank", 0, self.source, prior=0.2)

    def applicable(self, context: ReasoningContext) -> bool:
        return bool(context.recalled)

    def run(self, context: ReasoningContext) -> Finding | None:
        decisions: Sequence[Decision] = context.recalled
        states = context.history.states
        data: dict[str, list[float]] = {name: [] for name in ("next", "tank", *SOURCES)}
        actions = []
        for d in decisions:
            now, after = states[d.time], states[d.time + 1]
            if any(f"{s}.level" not in now.metadata["observed"] for s in SOURCES):
                continue  # a carried-forward value is not evidence
            data["next"].append(after.values["tank.level"])
            data["tank"].append(now.values["tank.level"])
            for s in SOURCES:
                data[s].append(now.values[f"{s}.level"])
            actions.append(d.action)
        n = len(actions)
        taken = sorted(set(actions))[1:]  # one action is the reference level
        for a in taken:
            data[f"action={a}"] = [float(x == a) for x in actions]
        controls = {"tank", *(f"action={a}" for a in taken)}
        if n < len(controls) + 30:
            return None

        time = decisions[-1].time
        for s in SOURCES:
            others = controls | (set(SOURCES) - {s})
            r = partial_correlation(data, "next", s, others)
            independent = fisher_z_independence_test(r, n, len(others), ALPHA)
            kind = CounterEvidence if independent else Evidence
            self.beliefs.update(s, kind(f"partial correlation {r:.2f}, n={n}", self.source,
                                        confidence=Confidence(0.95)), time)
            columns = sorted(others)
            rows = [[1.0, data[s][i], *(data[c][i] for c in columns)] for i in range(n)]
            self.weights[s] = ordinary_least_squares(rows, data["next"])[1]
        best = self.driver()
        self.timeline.append((time, best))
        if best is None:
            return Finding(self.name, None, 0.0, "no source is credibly the driver")
        confidence = self.beliefs.get(best).confidence
        return Finding(self.name, Relationship(best, "tank", "drives", self.weights[best], confidence), confidence)

    def driver(self) -> str | None:
        best = max(SOURCES, key=lambda s: self.beliefs.get(s).confidence)
        return best if self.beliefs.get(best).confidence > 0.5 else None

    def contribution(self, state: State) -> float:
        driver = self.driver()
        return self.weights[driver] * state.values.get(f"{driver}.level", 0.0) if driver else 0.0


def recall_window(state: State, memory: Any) -> tuple:
    """The decisions since the last inference, once per window."""
    decisions = [r.content for r in memory.retrieve("decision")]
    return tuple(decisions[-WINDOW:]) if decisions and len(decisions) % WINDOW == 0 else ()


CONDITIONS = {  # name -> (structure, governance)
    "neither": ("none", False),
    "structure_only": ("inferred", False),
    "governance_only": ("none", True),
    "both": ("inferred", True),
    "told_structure": ("told", True),
}


def build(condition: str, world: IntegratedWorld, seed: int) -> tuple[AdaptiveAgent, DriverInference]:
    structure, governance = CONDITIONS[condition]
    inference = DriverInference()

    def encode(state: State) -> float:
        level = state.values["tank.level"]
        if structure == "inferred":
            return level + inference.contribution(state)
        if structure == "told":
            return level + world.coupling * state.values.get(f"{world.driver(world.step_index)}.level", 0.0)
        return level

    agent = AdaptiveAgent(
        actions=tuple(NUDGES), encoder=encode, score_fn=lambda x: -x * x,
        models=AdaptiveModelGovernor(config=GovernorConfig(suspend_alpha=None, local_alpha=None)) if governance else RefittingModelManager(),
        executor=GuardedExecutor(world.act, ActionValidator(frozenset(NUDGES))),
        reasoners=(inference,) if structure == "inferred" else (),
        recall=recall_window if structure == "inferred" else None,
        events=EventStore(), rng=random.Random(f"{seed}/policy"))
    return agent, inference


def run_agent(condition: str, seed: int) -> dict[str, float]:
    world = IntegratedWorld(N_STEPS, seed)
    agent, inference = build(condition, world, seed)
    regrets: list[float] = []
    squared_error, scored = 0.0, 0
    pending: str | None = None
    while world.step_index < N_STEPS:
        observations = world.observe()
        if pending is not None:  # the next reading is the outcome of the last decision
            outcome = agent.receive_feedback(pending, observations[0].value)
            if outcome.prediction_error is not None:
                squared_error += outcome.prediction_error ** 2
                scored += 1
        # Regret is read before acting, since acting advances the world.
        possible = {a: world.regret(a) for a in NUDGES}
        cycle = agent.step(observations)
        regrets.append(possible[cycle.decision.action])
        pending = cycle.decision.id

    def belief_accuracy(start: int, end: int) -> float:
        believed, correct = None, 0
        timeline = dict(inference.timeline)
        for t in range(end):
            believed = timeline.get(t, believed)
            correct += t >= start and believed == world.driver(t)
        return correct / (end - start)

    row = {"regret": sum(regrets), "prediction_rmse": (squared_error / scored) ** 0.5}
    for i in range(4):
        row[f"regime_{i + 1}"] = sum(regrets[i * 400:(i + 1) * 400])
    if CONDITIONS[condition][0] == "inferred":
        row["belief_correct_before"] = belief_accuracy(WINDOW, world.driver_switch)
        row["belief_correct_after"] = belief_accuracy(world.driver_switch, N_STEPS)
    if isinstance(agent.models, AdaptiveModelGovernor):
        actions = [d.action for d in agent.models.decisions]
        row["switches"] = float(actions.count(RevisionAction.SWITCH))
        row["rollbacks"] = float(actions.count(RevisionAction.ROLLBACK))
        row["models_kept"] = float(len(agent.models.registry.records(ModelStatus.RETIRED, ModelStatus.SUPERSEDED)))
    return row


def _job(job: tuple[str, int]) -> dict[str, float]:
    return run_agent(*job)


def run_all(seeds: Sequence[int] = SEEDS, processes: int = 4) -> dict[str, list[dict[str, float]]]:
    jobs = [(c, s) for c in CONDITIONS for s in seeds]
    if processes == 1:
        rows = [_job(j) for j in jobs]
    else:
        with get_context("fork").Pool(processes) as pool:
            rows = pool.map(_job, jobs)
    results: dict[str, list[dict[str, float]]] = {c: [] for c in CONDITIONS}
    for (c, _), row in zip(jobs, rows):
        results[c].append(row)
    return results


def main() -> None:
    results = run_all()
    regret = {c: [r["regret"] for r in rows] for c, rows in results.items()}
    metrics = ["prediction_rmse", *(f"regime_{i}" for i in range(1, 5)), "switches", "rollbacks",
               "belief_correct_before", "belief_correct_after"]
    print(f"{'condition':<17}{'regret [95% CI]':>24}" + "".join(f"{m[-16:]:>17}" for m in metrics))
    for c, rows in results.items():
        low, high = mean_confidence_interval(regret[c])
        print(f"{c:<17}{mean(regret[c]):>9.0f} {f'[{low:.0f}, {high:.0f}]':>14}"
              + "".join(f"{mean(r[m] for r in rows):>17.2f}" if m in rows[0] else f"{'-':>17}" for m in metrics))

    def minus(a: str, b: str) -> list[float]:
        return [x - y for x, y in zip(regret[a], regret[b])]

    comparisons = {
        "H1 structure alone": (minus("structure_only", "neither"), None),
        "H1 governance alone": (minus("governance_only", "neither"), None),
        "structure, given governance": (minus("both", "governance_only"), None),
        "governance, given structure": (minus("both", "structure_only"), None),
        "H2 interaction": (minus("both", "structure_only"), minus("governance_only", "neither")),
        "inference vs. being told": (minus("both", "told_structure"), None),
    }
    tests = [compare_paired(a, b if b is not None else [0.0] * len(a)) for a, b in comparisons.values()]
    print(f"\n{'effect on regret (negative is better)':<40}{'difference':>11}  {'95% CI':<18}{'Holm p':>8}")
    for name, t, p in zip(comparisons, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{name:<40}{t.mean_difference:>11.0f}  {f'[{t.low:.0f}, {t.high:.0f}]':<18}{p:>8.4f}")


if __name__ == "__main__":
    main()
