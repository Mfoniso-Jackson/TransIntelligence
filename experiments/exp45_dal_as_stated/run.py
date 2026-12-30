"""Experiment 45, a correction: DAL with the detector its authors state.

Our rebuild of DAL (experiments 42 to 44) used the long, theoretical form of the detector's threshold. Section 3.2 of the paper
sets a much lower one for practice, log(n^(3/2) / d) with d = 1 / sqrt(T). We found this on reading the paper in full. Also, only
forced tries reached our detector. Algorithm 1 says so, but Remark 3.1 allows choices of the inner bandit to be watched too, for
actions outside the covering set, "which improves performance". Both readings are run here.

Everything here has been used before: this can weaken earlier conclusions, not make new ones. Two questions per arena:
1. DAL as stated: threshold and exploration rate from the paper, nothing tuned.
2. The best of all settings *on the test data itself*, which is unfair to ours.
Written down before running: if the best DAL is significantly better than ours anywhere, that is reported first and the paper changes;
if ours is no longer better where experiment 42, 43 or 44 said so, those claims against DAL are withdrawn.

Run: PYTHONPATH=. python experiments/exp45_dal_as_stated/run.py ARENA DIRECTORY     (routes42, routes43, atlas, or domains without a directory)
"""
from __future__ import annotations

import math
import sys
from functools import partial
from itertools import product
from multiprocessing import get_context
from statistics import mean

import numpy as np

from experiments.exp34_expecting_drift.players import WARMUP, Player, play
from experiments.exp34_expecting_drift.run import compare, print_family
from experiments.exp42_authors_code.rivals import Dal, _player, first_change, kl_gauss, onto_noise


class StatedDal(Dal):
    """`watch_all`: the inner bandit's own choices reach the detector too, which then looks at every tenth outcome, for speed."""

    def __init__(self, bonus: float, explore: float, watch_all: bool, horizon: int, k: int) -> None:
        self.watch_all = watch_all
        super().__init__(bonus, explore, 1.0, horizon, k)

    def learn(self, arm: int, reward: float) -> None:
        self.t += 1
        self.n[arm] += 1
        self.total[arm] += reward
        if not (self.forced or self.watch_all):
            return
        seen = self.history[arm]
        seen.append(reward)
        n, every = len(seen), 10 if self.watch_all else 1
        if n > 1 and n % every == 0 and first_change(np.asarray(seen), kl_gauss, math.log(n ** 1.5 * math.sqrt(self.horizon)), 1) is not None:
            self._restart()


def stated(bonus: float, explore: float, watch_all: bool, horizon: int) -> Player:
    return _player(partial(StatedDal, bonus, explore, watch_all, horizon), onto_noise)


AS_STATED = ("dal 4.0 1.0 forced", "dal 4.0 1.0 all")
GRID = {f"dal {b} {e} {'all' if w else 'forced'}": partial(stated, b, e, w) for b, e, w in product((0.4, 4.0), (1.0, 3.0, 10.0, 30.0, 100.0), (False, True))}
PLACES: dict = {}  # (unit of analysis, label) -> (place, seed, steps, scale)


def _job(job) -> float:
    name, where = job
    here, seed, n, scale = PLACES[where]
    return play(PLAY[name](n), here, seed, n)["regret"] / (n - WARMUP) / scale


def fill(arena: str, folder: str | None):
    """Our methods in this arena; the places go to PLACES."""
    from experiments.exp42_authors_code import run as r42
    from experiments.exp43_never_locked_out.run import PLAYERS
    ours = {c: (lambda n, c=c: PLAYERS[c]) for c in ("floored", "doubting")}
    if arena == "domains":
        for k, s in product(r42.CHANGING, r42.DOMAIN_SEEDS):
            here = partial(r42.stateless, k, r42.DOMAIN_STEPS, s)
            base = play(Player(), here(), s, r42.DOMAIN_STEPS)["regret"] / (r42.DOMAIN_STEPS - WARMUP)
            PLACES[s, k] = (here(), s, r42.DOMAIN_STEPS, base / 100)
        return ours
    if arena == "atlas":
        from experiments.exp44_ripe_atlas import run as r44
        from experiments.exp44_ripe_atlas.data import load, references
        for group in r44.GROUPS:
            for pair, here in load(folder, *group, r44.START, r44.DAYS).items():
                PLACES[group[0], pair] = (here, pair, here.domain.n_steps, references(here, WARMUP)["level"] / 100)
        return ours
    from experiments.exp37_real_data.run import hindsight
    if arena == "routes42":
        from experiments.exp42_authors_code import data
        ours["robust"] = r42.OURS["robust"]
    else:
        from experiments.exp43_never_locked_out import data
    wanted = {f"{a}-{b}" for a, b in data.PAIRS}
    for name, _, blocks in data.load(folder):
        if name in wanted:
            for b, here in blocks.items():
                PLACES[b, name] = (here, str((name, b)), here.domain.n_steps, hindsight(here)["level"] / 100)
    return ours


def main() -> None:
    global PLAY
    arena = sys.argv[1]
    ours = fill(arena, sys.argv[2] if len(sys.argv) > 2 else None)
    PLAY = {**ours, **GRID}
    jobs = [(c, w) for c in PLAY for w in PLACES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    units = sorted({u for u, _ in PLACES})

    def score(c: str) -> list[float]:
        return [mean(out[c, w] for w in PLACES if w[0] == u) for u in units]

    print(f"=== {arena}: {len(PLACES)} runs, {len(units)} units; regret in % of {'random play' if arena == 'domains' else 'the best latency'} ===")
    for c in sorted(PLAY, key=lambda c: mean(score(c))):
        print(f"  {c:<24}{mean(score(c)):.3f}{'   as stated' if c in AS_STATED else ''}")
    best = min(GRID, key=lambda c: mean(score(c)))
    print_family([compare(f"{o} - {c}{' (best in hindsight)' if c == best else ''}", score(o), score(c)) for o in ours for c in dict.fromkeys((*AS_STATED, best))])


if __name__ == "__main__":
    main()
