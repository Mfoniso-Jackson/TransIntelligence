"""Statistics for comparing conditions run on the same seeds
(docs/adaptive-model-governance.md).

Resampling methods, because regret is skewed and seeds are few: a
percentile bootstrap for intervals (Efron, 1979) and a paired sign-flip
permutation test for p-values (Fisher, 1935). `holm_adjust` controls the
family-wise error of many comparisons (Holm, 1979). All are seeded.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean
from typing import Sequence


def mean_confidence_interval(values: Sequence[float], level: float = 0.95, resamples: int = 2000,
                             seed: int = 0) -> tuple[float, float]:
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1.0 - level) / 2.0
    return means[int(tail * resamples)], means[min(int((1.0 - tail) * resamples), resamples - 1)]


@dataclass(frozen=True)
class PairedComparison:
    mean_difference: float  # a - b
    low: float
    high: float
    p_value: float
    n: int


def compare_paired(a: Sequence[float], b: Sequence[float], resamples: int = 2000, permutations: int = 50_000,
                   seed: int = 0) -> PairedComparison:
    """`a[i]` and `b[i]` must come from the same seed. The p-value is
    two-sided and can never be below `1 / (permutations + 1)`; keep that
    well under 0.05 divided by the number of comparisons being made, or
    no result can survive `holm_adjust`."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty samples")
    differences = [x - y for x, y in zip(a, b)]
    observed = abs(sum(differences))
    rng = random.Random(seed)
    # One random bit per pair picks its sign. Signed sums of up to ten
    # pairs are tabulated, so each permutation costs a few lookups.
    tables = []
    for start in range(0, len(differences), 10):
        sums = [0.0]
        for d in differences[start:start + 10]:
            sums = [s + d for s in sums] + [s - d for s in sums]
        tables.append(sums)
    threshold = observed - 1e-9 * max(observed, 1.0)
    extreme = sum(abs(sum(table[int(rng.random() * len(table))] for table in tables)) >= threshold
                  for _ in range(permutations))
    low, high = mean_confidence_interval(differences, resamples=resamples, seed=seed)
    return PairedComparison(mean(differences), low, high, (extreme + 1) / (permutations + 1), len(a))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p_values[i] * (len(p_values) - rank)))
        adjusted[i] = running
    return adjusted
