"""Experiment 36 -- the assembled agent where actions have lasting effects
(docs/phase10-transfer.md; the blueprint's experiment 35)

One `AdaptiveAgent` with four parts, each from an earlier experiment:

- drift: `DriftingModelManager` (experiment 35), against the same told that
  nothing changes
- structure: which source pushes the state (experiment 23), against ignoring
  the sources
- planning: 8 steps ahead, against one
- probing: `SelfModelInvestigator` (experiments 28-35), against none

It plays `stock` and `upkeep` (environments/domains/lasting.py). The agent's
settings come from the earlier experiments and were not tuned here. The
outside methods were tuned here, on development seeds (calibration.py).
`outages` was left out of all tuning, though the author had seen the
reference player run in it.

Regret is what a player earns less than `truth`, which knows the present
exactly but not the future, as a share of what random play loses to
`truth`. Differences are in percentage points of that.

Hypotheses, fixed before evaluation:

H1. Removing any one of the four parts costs something, on average over the
    six changing cells (2 worlds x drift, jumps, outages).
H2. The agent beats `everything`, a plain discounted regression on all
    readings with the same planning, on average over the six.
H3. Controls. Where a part should be useless, having it costs less than 1
    point (upper 95% limit): drift in `still`, structure in `undriven`,
    planning in `free`, each averaged over both worlds.
H4. In `outages`, the agent is less than 1 point worse than `everything`.

Falsified, in the blueprint's words, if removing any component costs
nothing in all of them.

Decision rule. Each part is kept in the recommended agent only if H1 holds
for it. The assembled agent is recommended over `everything` for problems
like these only if H2 holds.

Seeds 1300-1339.

Run: PYTHONPATH=. python experiments/exp36_assembled_agent/run.py
"""
from __future__ import annotations

from dataclasses import replace
from multiprocessing import get_context
from statistics import mean
from typing import Sequence

from environments.domains.lasting import CHANGES, CONTROLS, WORLDS
from experiments.exp36_assembled_agent.players import FULL, Outside, play
from transintelligence.evaluation import compare_paired, holm_adjust, mean_confidence_interval

SEEDS, N_STEPS = tuple(range(1300, 1340)), 2000
PLAYERS = {
    "agent": FULL,
    "no_drift": replace(FULL, models="steady"),
    "no_structure": replace(FULL, structure="none"),
    "no_planning": replace(FULL, horizon=1),
    "no_probing": replace(FULL, useful_for=None),
    "told_structure": replace(FULL, structure="told"),
    "old_governor": replace(FULL, models="governor", useful_for=None),
    "everything": Outside("everything", (0.995, 0.25)),
    "linucb": Outside("linucb", (0.98, 1.0)),
    "q_learning": Outside("q", (0.4, 0.02)),
    "truth": Outside("truth"),
    "random": Outside("random"),
}
SHOWN = tuple(PLAYERS)[:-2]
CHANGING = tuple((w, k) for w in WORLDS for k in CHANGES)
CELLS = CHANGING + tuple((w, k) for w in WORLDS for k in CONTROLS)


def _job(job) -> dict[str, float]:
    return play(PLAYERS[job[0]], *job[1:], N_STEPS)


def run_all(seeds: Sequence[int] = SEEDS, processes: int = 4) -> dict:
    jobs = [(c, w, k, s) for s in seeds for w, k in CELLS for c in PLAYERS]
    with get_context("fork").Pool(processes) as pool:
        return dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))


def main() -> None:
    out = run_all(SEEDS)

    def share(c: str, cells) -> list[float]:
        """Per seed, in percent."""
        return [100 * mean((out["truth", w, k, s]["reward"] - out[c, w, k, s]["reward"])
                           / (out["truth", w, k, s]["reward"] - out["random", w, k, s]["reward"]) for w, k in cells)
                for s in SEEDS]

    print("=== regret, percent of random play's (0 = knows the present) ===")
    print(" " * 16 + "".join(f"{w[:6]}/{k}".rjust(16) for w, k in CELLS) + "   six changing [95% CI]")
    for c in SHOWN:
        low, high = mean_confidence_interval(share(c, CHANGING))
        print(c.ljust(16) + "".join(f"{mean(share(c, (cell,))):16.1f}" for cell in CELLS)
              + f"{mean(share(c, CHANGING)):8.1f} [{low:.1f}, {high:.1f}]")

    print("\n=== the agent: share of steps with the right driver; probes ===")
    for cell in CELLS:
        runs = [out["agent", *cell, s] for s in SEEDS]
        print(f"{cell[0]:<8}{cell[1]:<10}{mean(r['driver_right'] for r in runs):6.0%}{mean(r['probes'] for r in runs):7.0f}")

    changing = "six changing"
    rows = [(f"H1 {c} - agent, {changing}", share(c, CHANGING), share("agent", CHANGING))
            for c in ("no_drift", "no_structure", "no_planning", "no_probing")]
    rows += [(f"H2 agent - everything, {changing}", share("agent", CHANGING), share("everything", CHANGING))]
    for part, kind in (("no_drift", "still"), ("no_structure", "undriven"), ("no_planning", "free")):
        cells = tuple((w, kind) for w in WORLDS)
        rows.append((f"H3 agent - {part}, {kind}", share("agent", cells), share(part, cells)))
    outages = tuple((w, "outages") for w in WORLDS)
    rows.append(("H4 agent - everything, outages", share("agent", outages), share("everything", outages)))
    rows += [(f"agent - everything, {w}", share("agent", cells), share("everything", cells))
             for w in WORLDS for cells in (tuple((w, k) for k in CHANGES),)]
    rows += [(f"agent - {c}, {changing}", share("agent", CHANGING), share(c, CHANGING))
             for c in ("told_structure", "old_governor", "linucb", "q_learning")]
    rows += [(f"{c} - agent, {w}", share(c, cells), share("agent", cells))
             for w in WORLDS for cells in (tuple((w, k) for k in CHANGES),)
             for c in ("no_drift", "no_structure", "no_planning", "no_probing")]
    tests = [compare_paired(a, b) for _, a, b in rows]
    print(f"\n=== differences in points (Holm over all {len(rows)}) ===")
    for (name, _, _), t, p in zip(rows, tests, holm_adjust([t.p_value for t in tests])):
        print(f"{name:<44}{t.mean_difference:>7.2f} [{t.low:6.2f}, {t.high:6.2f}]  p={p:.4f}")


if __name__ == "__main__":
    main()
