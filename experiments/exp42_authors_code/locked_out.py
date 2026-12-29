"""Experiment 42, afterwards: the block where `robust` lost most (Central to Tokyo, block 9).

Run: PYTHONPATH=. python experiments/exp42_authors_code/locked_out.py REGIONS_DIR
"""
import math
import sys
from collections import Counter
from statistics import mean

from experiments.exp34_expecting_drift.players import WARMUP, play
from experiments.exp42_authors_code.data import load
from experiments.exp42_authors_code.run import OURS


def main() -> None:
    here = next(blocks for name, _, blocks in load(sys.argv[1]) if name == "Central-Tokyo")[9]
    d, tries = here.domain, []
    n, step = d.n_steps, here.step

    def noted(trial, action):
        tries.append((trial, action))
        return step(trial, action)

    here.step = noted
    for name, make in OURS.items():
        tries.clear()
        result = play(make(n), here, "('Central-Tokyo', 9)", n)
        seen = [round(math.exp(d.outcomes[a][t]) / 1000) for t, a in tries if t < WARMUP and a == "direct"]
        later = [t for t, a in tries if t >= WARMUP and a == "direct"]
        print(f"{name}: mean regret {result['regret'] / (n - WARMUP):.0f} us; steps on each route:", dict(Counter(a for t, a in tries if t >= WARMUP)))
        print(f"  direct in the warm-up, ms: {seen}\n  its next tries, ms: {[round(math.exp(d.outcomes['direct'][t]) / 1000) for t in later[:15]]}, steps {later[:15]}")
        print(f"  tried {len(later)} times after the warm-up, last at step {later[-1] if later else None}, first after step 200: {next((t for t in later if t > 200), None)}")
    print("mean level over the block, ms:", {a: round(mean(d.levels[a]) / 1000, 1) for a in d.actions})


if __name__ == "__main__":
    main()
