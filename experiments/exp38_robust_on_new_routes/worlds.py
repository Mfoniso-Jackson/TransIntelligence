"""Simulated links for development: options whose levels wander slowly and
now and then shift, seen through noise with or without a long tail."""
from __future__ import annotations

import random
from array import array

from experiments.exp34_expecting_drift.players import Away
from experiments.exp37_real_data.data import Recorded


def simulated_links(seed: int, n_steps: int, long_tail: bool, shift_every: int) -> Away:
    r = random.Random(f"{seed}/{shift_every}")
    levels, outcomes = {}, {}
    for option in "abcde":
        base, wander, shift = r.choice((0.0, 0.02, 0.05, 0.1, 0.4)), 0.0, 0.0
        level, seen = array("d"), array("d")
        for _ in range(n_steps):
            wander = 0.9995 * wander + r.gauss(0.0, 0.0006)
            if r.random() < 1 / shift_every:
                shift = r.gauss(0.0, 0.12)
            noise, u, slow = r.gauss(0.0, 0.05), r.random(), r.expovariate(1 / 0.35)
            level.append(base + wander + shift)
            seen.append(level[-1] + noise + (slow if long_tail and u < 0.04 else 0.0))
        levels[option], outcomes[option] = level, seen
    return Away(Recorded(outcomes, levels, -1.0))
