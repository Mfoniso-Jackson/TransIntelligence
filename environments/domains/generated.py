"""Generated domains for experiments 34 and 35 (docs/phase10-transfer.md).

Experiment 33's three domains have been studied, so they can no longer
serve as an independent test. Here a seed draws a whole new problem: how
many actions, how states are distributed, how outcomes depend on them, and
how noisy they are. The `kind` says how the world changes. Four of the
kinds (cycles, swaps, shocks, bursts) are ones no method was developed on.
`LATER_KINDS` were added for experiment 35, for the same reason.

The `still` kind never changes. It is a control: adapting cannot help.
"""
from __future__ import annotations

import math
import random
from itertools import accumulate

KINDS = ("cycles", "swaps", "shocks", "bursts", "mixed", "state_irrelevant", "still")
LATER_KINDS = ("ramps", "outages", "tilts", "speeding_up")
SHAPES = {
    "linear": lambda x: x,
    "root": lambda x: 1.5 * math.copysign(math.sqrt(abs(x)), x),
    "level_off": lambda x: 1.5 * math.tanh(x),
    "hump": lambda x: 1.0 - x * x,
}


class GeneratedDomain:
    sign = 1.0

    def __init__(self, kind: str, n_trials: int, seed: int) -> None:
        if kind not in KINDS + LATER_KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        rng = random.Random(f"{seed}/{kind}")
        self.name, self.n_trials = kind, n_trials
        self.actions = tuple(f"option_{i}" for i in range(1, rng.randint(4, 8) + 1))
        self.shape = rng.choice(tuple(SHAPES))
        self.binary = kind == "mixed"
        self.noise = rng.uniform(0.4, 1.0)
        self.heavy_tails = rng.random() < 0.5
        self._noise = random.Random(f"{seed}/{kind}/noise")
        self.states = self._draw_states(rng)
        self.level, self.slope = self._histories(kind, rng)

    # -- how it is drawn -----------------------------------------------

    def _draw_states(self, rng: random.Random) -> list[float]:
        how = rng.choice(("uniform", "bell", "persistent"))
        if how == "uniform":
            return [rng.uniform(-1.7, 1.7) for _ in range(self.n_trials)]
        if how == "bell":
            return [rng.gauss(0.0, 1.0) for _ in range(self.n_trials)]
        states, x = [], 0.0
        for _ in range(self.n_trials):
            x = 0.9 * x + rng.gauss(0.0, math.sqrt(1 - 0.81))
            states.append(x)
        return states

    def _histories(self, kind: str, rng: random.Random):
        """Per action, its level and slope at every trial."""
        n = self.n_trials
        first = {a: (rng.gauss(0.0, 1.0), rng.gauss(0.0, 0.5)) for a in self.actions}
        constant = {a: [first[a][1]] * n for a in self.actions}

        def walk(steps):
            """Wanders, and is drawn gently back towards zero."""
            return list(accumulate(steps, lambda x, step: x * (1 - 1 / 1000) + step, initial=0.0))[1:]

        if kind == "still":
            return {a: [first[a][0]] * n for a in self.actions}, constant
        if kind == "state_irrelevant":
            return ({a: [first[a][0] + w for w in walk(rng.gauss(0.0, 0.04) for _ in range(n))] for a in self.actions},
                    {a: [0.0] * n for a in self.actions})
        if kind == "cycles":
            level = {}
            for a in self.actions:
                size, period, start = rng.uniform(0.5, 1.5), rng.uniform(500, 3000), rng.uniform(0, 2 * math.pi)
                level[a] = [first[a][0] + size * math.sin(start + 2 * math.pi * t / period) for t in range(n)]
            return level, constant
        if kind == "shocks":  # the same for all actions, so the ranking changes only slowly
            common = walk(rng.gauss(0.0, 0.05) + (rng.gauss(0.0, 2.0) if rng.random() < 1 / 300 else 0.0) for _ in range(n))
            own = {a: walk(rng.gauss(0.0, 0.015) for _ in range(n)) for a in self.actions}
            return {a: [first[a][0] + c + w for c, w in zip(common, own[a])] for a in self.actions}, constant
        if kind == "bursts":  # long quiet spells, then everything moves quickly for a while
            moving, busy = [], False
            for _ in range(n):
                busy = rng.random() > 1 / 200 if busy else rng.random() < 1 / 800
                moving.append(0.12 if busy else 0.004)
            return {a: [first[a][0] + w for w in walk(rng.gauss(0.0, s) for s in moving)] for a in self.actions}, constant
        if kind == "ramps":  # each option improves or declines steadily, turning round now and then
            level = {}
            for a in self.actions:
                x, pace, level[a] = first[a][0], rng.choice((-1, 1)) * rng.uniform(0.001, 0.004), []
                for _ in range(n):
                    if rng.random() < 1 / 1000 or abs(x) > 2.5 and x * pace > 0:
                        pace = -pace
                    x += pace
                    level[a].append(x)
            return level, constant
        if kind == "outages":  # an option fails for a while, then is exactly as good as before
            level = {}
            for a in self.actions:
                down, level[a] = False, []
                for _ in range(n):
                    down = rng.random() > 1 / 150 if down else rng.random() < 1 / 1000
                    level[a].append(first[a][0] - 3.0 * down)
            return level, constant
        if kind == "tilts":  # what changes is how an option's outcome depends on the state
            slope = {}
            for a in self.actions:
                s, slope[a] = first[a][1], []
                for _ in range(n):
                    if rng.random() < 1 / 800:
                        s = rng.gauss(0.0, 1.0)
                    slope[a].append(s)
            return {a: [first[a][0]] * n for a in self.actions}, slope
        if kind == "speeding_up":  # hardly any drift at first, a lot by the end
            pace = [0.002 * 40 ** (t / n) for t in range(n)]
            return {a: [first[a][0] + w for w in walk(rng.gauss(0.0, s) for s in pace)] for a in self.actions}, constant
        now, level, slope = dict(first), {a: [] for a in self.actions}, {a: [] for a in self.actions}
        for _ in range(n):
            if kind == "swaps" and rng.random() < 1 / 250:  # two actions trade places
                a, b = rng.sample(self.actions, 2)
                now[a], now[b] = now[b], now[a]
            if kind == "mixed":  # every action wanders, and now and then one is replaced
                now = {a: (l + rng.gauss(0.0, 0.015), s) for a, (l, s) in now.items()}
                if rng.random() < 1 / 400:
                    now[rng.choice(self.actions)] = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 0.5))
            for a in self.actions:
                level[a].append(now[a][0])
                slope[a].append(now[a][1])
        return level, slope

    # -- the domain ----------------------------------------------------

    def state(self, trial: int) -> float:
        return self.states[trial]

    def expected(self, trial: int, action: str) -> float:
        value = self.level[action][trial] + self.slope[action][trial] * SHAPES[self.shape](self.states[trial])
        return 1.0 / (1.0 + math.exp(-1.5 * value)) if self.binary else value

    def step(self, trial: int, action: str) -> float:
        r, mean = self._noise, self.expected(trial, action)
        if self.binary:
            return float(r.random() < mean)
        draw = r.gauss(0.0, 1.0)
        if self.heavy_tails:  # Student's t with 4 degrees of freedom, scaled to the same spread
            draw /= math.sqrt(sum(r.gauss(0.0, 1.0) ** 2 for _ in range(4)) / 4) * math.sqrt(2)
        return mean + self.noise * draw
