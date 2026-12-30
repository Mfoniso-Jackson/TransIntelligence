"""Reruns the real-network comparisons quoted in Tables 1 and 2 of the paper and saves what the experiments did not: the score of
every unit (block or group). From those, intervals of the *ratio* of regrets, resampling both methods together.

The committed interval divides a resampled difference by the rival's fixed mean, so it can pass -100%. The first column repeats it, to
show that the rerun is the same run. Players, settings and seeds are the experiments' own; nothing is chosen here.

Run: PYTHONPATH=. python docs/milestone12/audit/rerun_units.py ARENA FOLDER [SMPYBANDITS PARETOBANDIT LIBRARIES]
     ARENA: links37, routes38, routes42, routes43, atlas44. Then, without data: ... rerun_units.py table
"""
from __future__ import annotations

import json
import random
import sys
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from transintelligence.evaluation import compare_paired

HERE = Path(__file__).parent
OURS = {"links37": "doubting", "routes38": "robust", "routes42": "robust", "routes43": "floored", "atlas44": "floored"}
PLACES: dict = {}  # (unit, label) -> (place, seed, steps, scale)
PLAY: dict = {}


def _job(job) -> float:
    from experiments.exp34_expecting_drift.players import WARMUP, play
    name, where = job
    here, seed, n, scale = PLACES[where]
    return play(PLAY[name](n), here, seed, n)["regret"] / (n - WARMUP) / scale


def fill(arena: str, folder: str) -> None:
    from experiments.exp34_expecting_drift.players import discounted, windowed
    from experiments.exp42_authors_code import run as r42
    from experiments.exp43_never_locked_out import run as r43
    from experiments.exp45_dal_as_stated import run as r45
    if arena == "links37":
        from experiments.exp37_real_data import data, run as r37
        for (z, b), here in data.link_blocks(data.read_links(folder)).items():
            PLACES[b, z] = (here, str(("links", z, b)), here.domain.n_steps, 1.0)
        PLAY.update({c: (lambda n, c=c: r37.players(n)[c]) for c in ("doubting", "linucb", "linucb_away")})
        return
    if arena == "routes38":
        from experiments.exp38_robust_on_new_routes import data, run as r38
        from experiments.exp37_real_data.run import hindsight
        wanted = {f"{a}-{b}" for a, b in data.PAIRS}
        for name, _, blocks in data.load(folder):
            for b, here in blocks.items() if name in wanted else ():
                PLACES[b, name] = (here, str((name, b)), here.domain.n_steps, hindsight(here)["level"] / 100)
        PLAY.update({c: (lambda n, c=c: r38.PLAYERS[c]) for c in ("robust", "linucb_away", "linucb_long")})
        return
    r45.fill("atlas" if arena == "atlas44" else arena, folder)
    PLACES.update(r45.PLACES)
    PLAY["dal as stated"] = partial(r45.stated, 4.0, 1.0, False)
    if arena == "routes42":
        from experiments.exp42_authors_code import rivals
        rivals.PACKAGES.update(zip(("smpybandits", "paretobandit", "libraries"), sys.argv[3:6]))
        PLAY.update({c: r42.ROUTES[c] for c in ("robust", "linucb_away", "linucb_long", "glr")})
        PLAY["glr, hindsight"] = lambda n: rivals.glr_gauss(10.0, 0.01, n)
        PLAY["dal, hindsight"] = partial(r45.stated, 4.0, 30.0, False)
        PLAY["linucb, hindsight"] = lambda n: discounted(0.99, 1.0)
        return
    PLAY.update({c: (lambda n, c=c: r43.PLAYERS[c]) for c in ("floored", "doubting", *r43.LINUCB)})
    if arena == "routes43":
        PLAY["linucb, hindsight"] = lambda n: discounted(0.995, 2.0)
        PLAY["linucb, hindsight, wider grid"] = lambda n: discounted(0.999, 2.0)
        PLAY["dal, hindsight"] = partial(r45.stated, *DAL_BEST_43)
    else:
        PLAY["linucb tuned"] = lambda n: discounted(0.998, 2.0)
        PLAY["window tuned"] = lambda n: windowed(1000, 2.0)
        PLAY["linucb, hindsight"] = lambda n: discounted(0.999, 2.0)
        PLAY["window, hindsight"] = lambda n: windowed(1000, 1.0)


DAL_BEST_43 = (4.0, 30.0, False)  # as printed in exp45's output/routes43.txt


def ratio(ours: list[float], theirs: list[float], resamples: int = 10_000) -> tuple[float, float]:
    rng, n = random.Random(0), len(ours)
    values = []
    for _ in range(resamples):
        pick = [rng.randrange(n) for _ in range(n)]
        values.append(100 * (sum(ours[i] for i in pick) / sum(theirs[i] for i in pick) - 1))
    values.sort()
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def table() -> None:
    for arena, mine in OURS.items():
        path = HERE / f"units_{arena}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        print(f"\n{arena}: {mine} against, {len(d[mine])} units")
        for rival in d:
            if rival in ("units", mine):
                continue
            t, base = compare_paired(d[mine], d[rival]), mean(d[rival])
            low, high = ratio(d[mine], d[rival])
            print(f"  {rival:<30}{100 * t.mean_difference / base:7.1f}%  committed [{100 * t.low / base:7.1f}, {100 * t.high / base:6.1f}]   ratio [{low:6.1f}, {high:6.1f}]")


def main() -> None:
    if sys.argv[1] == "table":
        return table()
    arena = sys.argv[1]
    fill(arena, sys.argv[2])
    jobs = [(c, w) for c in PLAY for w in PLACES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
    units = sorted({u for u, _ in PLACES})
    d = {"units": [str(u) for u in units], **{c: [mean(out[c, w] for w in PLACES if w[0] == u) for u in units] for c in PLAY}}
    (HERE / f"units_{arena}.json").write_text(json.dumps(d) + "\n")
    print(arena, len(PLACES), "runs per player,", len(units), "units")


if __name__ == "__main__":
    main()
