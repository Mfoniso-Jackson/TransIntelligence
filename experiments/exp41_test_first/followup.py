"""After the fact: a fairer `retest`, which learns between its tests.

An automated review pointed out that `retest` pays for the answer of the
model in use at every step and then ignores it. Two versions that do not:

- `retest, suggested`: the original settings, with those answers added in.
  It still changes model only at the end of a round of tests, as before.
- `retest, learning`: adds them in, forgets a little at every step, and may change model at any
  time. Settings chosen on the development data, by the rule all methods had.
  The best of them never tests again at all, so it is really "sample, then stay while it works".

The test questions were used once already, and the outcome for the other
methods is known. So this corrects a rival; it is not a new test. The committed
results stay as they are. Whatever comes out replaces the claim about `retest`,
in its favour or not: H1 and H2 against it are repeated, Holm over these six lines.

Run: PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/exp41_test_first/followup.py DATA_DIR develop|test
"""
from __future__ import annotations

import sys
from itertools import product
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp39_routing_models.routing import PRICES, blocks, load
from experiments.exp41_test_first import calibration, run
from experiments.exp41_test_first.players import KINDS, LENGTH, SAMPLE, Retest
from transintelligence.evaluation import compare_paired, holm_adjust


class RetestLearning(Retest):
    """Mean worth per model from tests and from use. `keep` fades old
    evidence at each round of tests, `fade` at every step."""

    def __init__(self, k: int, size: int, n: int, every: int, again: int, keep: float, fade: float, any_time: bool) -> None:
        super().__init__(k, size, n, every, again, keep)
        self.fade, self.any_time = fade, any_time

    def start(self, x: np.ndarray, worth: np.ndarray) -> None:
        self.total, self.weight = worth.sum(0), np.full(worth.shape[1], float(len(worth)))
        self.model = int(self.total.argmax())

    def _add(self, worth: np.ndarray, seen: np.ndarray) -> None:
        self.total, self.weight = self.fade * self.total + worth * seen, self.fade * self.weight + seen
        if self.any_time:
            self.model = int((self.total / self.weight).argmax())

    def observe(self, x: np.ndarray, model: int, y: float, step: int) -> None:
        seen = np.zeros(len(self.total))
        seen[model] = 1.0
        self._add(np.full(len(seen), y), seen)

    def observe_all(self, worth: np.ndarray, step: int) -> None:
        if step % self.every == 0:
            self.total, self.weight = self.keep * self.total, self.keep * self.weight
        self._add(worth, np.ones(len(worth)))
        if step % self.every == self.again - 1:
            self.model = int((self.total / self.weight).argmax())


def learning(every: int, again: int, keep: float, fade: float, any_time: bool):
    return lambda k, size, n: RetestLearning(k, size, n, every, again, keep, fade, any_time)


GRID = {(f"retest every {e}, {a}, fade {f}", m): learning(e, a, 1.0, f, True)
        for e, a, f, m in product((500, 1000, LENGTH), (10, 20), (0.99, 0.995, 0.998, 1.0), (20, 50, 100)) if e < LENGTH or a == 10}
SUGGESTED = learning(1000, 20, 0.6, 1.0, False), 50
# Best of 60 on the development data (`output/followup_develop.txt`). It never tests
# again: a sample of 20, then the best mean so far, forgetting 0.5% a step.
CHOSEN = GRID["retest every 3000, 10, fade 0.995", 20], 20


def test() -> None:
    run.PLAYERS |= {"retest, suggested": SUGGESTED, "retest, learning": CHOSEN}
    names = ("manager", "learns", "commit", "retest", "retest, suggested", "retest, learning")
    for pool in run.POOLS:
        path = f"{sys.argv[1]}/{pool}.npz"
        run.DATA[pool] = load(path), np.load(path)["topic"]
    streams = [(pool, b) for pool in run.POOLS for b in range(len(blocks(len(run.DATA[pool][1]), SAMPLE + LENGTH, run.SEED)))]
    jobs = [(c, *s, p, k) for c in names for s in streams for p in PRICES for k in KINDS]
    with get_context("fork").Pool(4) as workers:
        out = dict(zip(jobs, workers.map(run._job, jobs, chunksize=2)))

    def points(c: str, kinds=KINDS) -> list[float]:
        return [100 * mean(out[c, *s, p, k] for p in PRICES for k in kinds) for s in streams]

    print(f"=== mean worth x 100 after bills, {len(streams)} streams ===\n" + " " * 22 + "".join(k.rjust(9) for k in KINDS) + "     all")
    for c in names:
        print(c.ljust(22) + "".join(f"{mean(points(c, (k,))):9.2f}" for k in KINDS) + f"{mean(points(c)):8.2f}")
    rows = [(label, a, b, kinds) for a, b in (("manager", "retest, suggested"), ("manager", "retest, learning"), ("learns", "retest, learning"))
            for label, kinds in (("H1 real answers: ", run.REAL), ("H2 all kinds: ", KINDS))]
    tests = [compare_paired(points(a, kinds), points(b, kinds)) for _, a, b, kinds in rows]
    print("\n=== difference in points [95% CI], Holm within this table ===")
    for (label, a, b, _), t, p in zip(rows, tests, holm_adjust([t.p_value for t in tests])):
        verdict = "inconclusive" if p >= 0.05 else "better" if t.mean_difference > 0 else "WORSE"
        print(f"{label}{a} - {b}".ljust(54) + f"{t.mean_difference:+6.2f} [{t.low:+.2f}, {t.high:+.2f}]  p={p:.4f}  {verdict}")


if __name__ == "__main__":
    if sys.argv[2] == "test":
        test()
    else:
        calibration.GRIDS["develop"] = GRID | {("retest, suggested", 50): SUGGESTED[0]}
        calibration.main()
