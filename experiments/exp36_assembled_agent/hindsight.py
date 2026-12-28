"""Experiment 36, afterwards: does H2 survive giving `everything` its best
settings in hindsight, chosen on the evaluation seeds themselves? That
favours it unfairly. It was tuned without `outages`, where it lost most.
Not part of the committed design.

Run: PYTHONPATH=. python experiments/exp36_assembled_agent/hindsight.py
"""
from multiprocessing import get_context
from statistics import mean

from experiments.exp36_assembled_agent.players import FULL, Outside, play
from experiments.exp36_assembled_agent.run import CHANGING, N_STEPS, SEEDS
from transintelligence.evaluation import compare_paired

PLAYERS = {"agent": FULL, "truth": Outside("truth"), "random": Outside("random"),
           **{f"everything {s}": Outside("everything", s)
              for s in ((0.98, 0.25), (0.98, 0.5), (0.98, 1.0), (0.99, 0.25), (0.99, 0.5), (0.99, 1.0), (0.995, 0.5), (0.995, 1.0))}}


def _job(job) -> float:
    return play(PLAYERS[job[0]], *job[1:], N_STEPS)["reward"]


def main() -> None:
    jobs = [(c, w, k, s) for s in SEEDS for w, k in CHANGING for c in PLAYERS]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))

    def share(c, cells):
        return [100 * mean((out["truth", w, k, s] - out[c, w, k, s]) / (out["truth", w, k, s] - out["random", w, k, s])
                           for w, k in cells) for s in SEEDS]

    agent = share("agent", CHANGING)
    print(" " * 26 + "".join(f"{w}/{k}".rjust(16) for w, k in CHANGING) + "    mean   agent minus this [95% CI]")
    for c in PLAYERS:
        if c in ("truth", "random"):
            continue
        t = compare_paired(agent, share(c, CHANGING))
        print(c.ljust(26) + "".join(f"{mean(share(c, (cell,))):16.1f}" for cell in CHANGING)
              + f"{mean(share(c, CHANGING)):8.1f}   {t.mean_difference:.2f} [{t.low:.2f}, {t.high:.2f}] p={t.p_value:.4f}")


if __name__ == "__main__":
    main()
