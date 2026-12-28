"""Experiment 35, afterwards: does H1 depend on how regret is averaged?

The evaluation took regret as a share of random play's; experiment 34 used
raw regret. This repeats H1 on the same runs with raw regret. It was not
part of the committed design.

Run: PYTHONPATH=. python experiments/exp35_doubting_unchecked_answers/raw_regret.py
"""
from experiments.exp35_doubting_unchecked_answers.run import (
    AWAY_SEEDS, AWAY_TRIALS, CHANGING, compare, print_family, run_places,
)


def main() -> None:
    out = run_places(("doubting", "linucb"), CHANGING, AWAY_SEEDS, AWAY_TRIALS)

    def regrets(c: str, k: str) -> list[float]:
        return [out[c, k, s]["regret"] for s in AWAY_SEEDS]

    print("raw regret, Holm over the ten")
    print_family([compare(f"doubting - linucb, {k}", regrets("doubting", k), regrets("linucb", k)) for k in CHANGING])


if __name__ == "__main__":
    main()
