"""Simulated routes, for development: options of very different length and small
noise, whose levels wander, now and then change for good, and have slow spells."""
from __future__ import annotations

import random
from array import array

from experiments.exp34_expecting_drift.players import WARMUP, Away
from experiments.exp37_real_data.data import Recorded


def simulated_routes(seed: int, n_steps: int, early_spell: bool, shift_every: int = 15000, spell_every: int = 4000) -> Away:
    """With `early_spell` the best option is slow for a while from near the end of the warm-up."""
    r = random.Random(f"{seed}/{early_spell}/{shift_every}/{spell_every}")
    gaps = [0.0] + [r.choice((0.005, 0.015, 0.05, 0.15, 0.35)) * r.uniform(0.7, 1.3) for _ in range(5)]
    r.shuffle(gaps)
    options = [f"route {i}" for i in range(6)]
    levels, outcomes = {}, {}
    for option, gap in zip(options, gaps):
        noise, tail = r.choice((0.0005, 0.002, 0.01)), r.random() < 0.5
        wander = shift = spell = 0.0
        ends = 0
        begins = WARMUP + r.randint(-20, 20) if early_spell and gap == 0.0 else -1
        level, seen = array("d"), array("d")
        for t in range(n_steps):
            wander = 0.9995 * wander + r.gauss(0.0, 0.0001)
            if r.random() < 1 / shift_every:
                shift = r.gauss(0.0, 0.03)
            if t == begins or r.random() < 1 / spell_every:
                spell, ends = r.uniform(0.05, 0.6), t + round(r.lognormvariate(4.0, 1.0))
            slow = spell if t < ends else 0.0
            level.append(gap + wander + shift + slow)
            u, late = r.random(), r.expovariate(1 / 0.1)
            seen.append(level[-1] + r.gauss(0.0, noise) + (late if tail and u < 0.02 else 0.0))
        levels[option], outcomes[option] = level, seen
    return Away(Recorded(outcomes, levels, -1.0))
