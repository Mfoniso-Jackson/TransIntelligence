"""Experiment 37 -- does it hold on real data? (docs/real-data.md)

- `links`: AWS, Virginia, 100 days. From each of six zones, which of five
  other zones answers fastest? One choice every 10 seconds. The best link
  changes in some zones (a to d) and hardly ever in others (e, f).
- `clicks`: KuaiRand. Which of ten video topics to show? The topics differ,
  and their ranking showed no change by day.

No player sees more than the outcome of its own choice. Every setting was
fixed in simulation: nothing was tuned on real data, and no method had been
run on either dataset when this was committed. The author had seen the
summaries in docs/real-data.md, which use all of the data. They informed the
hypotheses, not the settings.

Units. `links`: 20 blocks of five days, averaged over zones because zones
share links. Players start afresh in each. `clicks`: 10 consecutive blocks.

Hypotheses. "Not worse" means that the upper 95% limit of the difference in
regret is under 10%.

H1. links: `doubting`, the recommended method, is not worse than `linucb`.
H2. links: it is better than `moving_average`, the rule of practice.
H3. links, zones a to d: it is better than `no_drift`, the same method told
    that nothing changes.
H4. links, zones e and f: what it gives up against `no_drift` is under 1%
    of the best link's latency (upper limit).
H5. clicks: it is not worse than `no_drift`. A control, expected to be
    close: least doubt has cost 14% where nothing changes (experiment 35).

Decision. "The advantage holds on real data" may be claimed only if H1 and
H2 hold. Whether it is worth anything is a separate question: savings
under 1% of latency will be called negligible, whatever their p-value.

Run: PYTHONPATH=. python experiments/exp37_real_data/run.py LINKS_DIR KUAIRAND_DIR
"""
from __future__ import annotations

import sys
from multiprocessing import get_context
from statistics import mean

from experiments.exp34_expecting_drift.players import Player, discounted, drifting, play, windowed
from experiments.exp34_expecting_drift.run import LINUCB, LINUCB_AWAY, USEFUL_FOR, WINDOW, compare, print_family
from experiments.exp35_doubting_unchecked_answers.run import LEAST_DOUBT
from experiments.exp37_real_data.data import STEPS_PER_HOUR, ZONES, click_blocks, link_blocks, read_clicks, read_links
from experiments.exp37_real_data.rivals import ChangeDetectingUCB, MovingAverage
from transintelligence.evaluation import compare_paired

N_CLICK_BLOCKS = 10
MOVING_AVERAGE = (0.03, 0.1)  # see calibration.py


def players(n_steps: int) -> dict[str, Player]:
    return {
        "doubting": drifting(USEFUL_FOR, least_doubt=LEAST_DOUBT),
        "no_drift": drifting(USEFUL_FOR, rates=(0.0,)),
        "linucb": discounted(*LINUCB),
        "linucb_away": discounted(*LINUCB_AWAY),
        "window_linucb": windowed(*WINDOW),
        "change_detecting": Player(bandit=lambda actions: ChangeDetectingUCB(actions, n_steps)),
        "moving_average": Player(bandit=lambda actions: MovingAverage(actions, *MOVING_AVERAGE)),
        "random": Player(),
    }


NAMES = tuple(players(1))
PLACES: dict = {}  # filled before the workers are forked


def _job(job) -> dict[str, float]:
    name, where = job
    here = PLACES[where]
    n = here.domain.n_steps
    result = play(players(n)[name], here, seed=str(where), n_trials=n)
    return {"regret": result["regret"] / (n - 100), "retries": result["retries"] / n}


def hindsight(here, warmup: int = 100) -> dict[str, float]:
    """Two references that see every option's outcome: the best single
    option, and whichever was best in the 360 steps before: an hour on the
    links, but no fixed time for clicks, whose steps are showings."""
    d = here.domain
    steps = range(warmup, d.n_steps)
    best = [max(d.sign * d.levels[a][t] for a in d.actions) for t in steps]
    fixed = min(mean(b - d.sign * d.levels[a][t] for b, t in zip(best, steps)) for a in d.actions)
    total, choice = 0.0, d.actions[0]
    for i, t in enumerate(steps):
        if t % STEPS_PER_HOUR == 0 or i == 0:
            recent = range(max(0, t - STEPS_PER_HOUR), t)
            choice = max(d.actions, key=lambda a: d.sign * mean(d.outcomes[a][r] for r in recent))
        total += best[i] - d.sign * d.levels[choice][t]
    return {"best_single": fixed, "last_hours_best": total / len(best), "level": mean(d.sign * b for b in best)}


def main() -> None:
    links_dir, clicks_dir = sys.argv[1:3]
    PLACES.update({("links", *k): v for k, v in link_blocks(read_links(links_dir)).items()})
    PLACES.update({("clicks", k): v for k, v in click_blocks(read_clicks(clicks_dir), N_CLICK_BLOCKS).items()})
    jobs = [(c, w) for w in PLACES for c in NAMES]
    with get_context("fork").Pool(4) as pool:
        out = dict(zip(jobs, pool.map(_job, jobs, chunksize=1)))
        seen = dict(zip(PLACES, pool.map(hindsight, PLACES.values(), chunksize=1)))
    blocks = sorted({w[2] for w in PLACES if w[0] == "links"})
    everything = {**{(c, w): out[c, w]["regret"] for c, w in jobs},
                  **{(c, w): r[c] for w, r in seen.items() for c in ("best_single", "last_hours_best")}}
    shown = NAMES + ("best_single", "last_hours_best")

    def links(c: str, zones: str) -> list[float]:
        """Per block, over those zones that have it."""
        return [mean(v) for b in blocks for v in ([everything[c, ("links", z, b)] for z in zones if ("links", z, b) in PLACES],) if v]

    def clicks(c: str) -> list[float]:
        return [100 * everything[c, ("clicks", b)] for b in range(N_CLICK_BLOCKS)]

    print("=== links: mean regret in microseconds per call (share of retries) ===")
    print(" " * 18 + "".join(f"zone {z}".rjust(10) for z in ZONES) + f"{'all':>10}{'a to d':>10}{'e, f':>10}{'worst block':>13}")
    for c in shown:
        row = [mean(links(c, z)) for z in (*ZONES, ZONES, "abcd", "ef")]
        retries = f"  ({mean(out[c, w]['retries'] for w in PLACES if w[0] == 'links'):.2%})" if c in NAMES else ""
        print(c.ljust(18) + "".join(f"{v:10.2f}" for v in row) + f"{max(links(c, ZONES)):13.2f}" + retries)
    level = {zones: mean(r["level"] for w, r in seen.items() if w[0] == "links" and w[1] in zones) for zones in (ZONES, "abcd", "ef")}
    print("best link's latency:", {k: round(v) for k, v in level.items()}, "blocks per zone:", {z: sum(w[:2] == ("links", z) for w in PLACES) for z in ZONES})

    print("\n=== clicks: mean regret in clicks per 100 showings (share of retries) ===")
    for c in shown:
        retries = f"  ({mean(out[c, w]['retries'] for w in PLACES if w[0] == 'clicks'):.2%})" if c in NAMES else ""
        print(c.replace("last_hours_best", "last_360_best").ljust(18) + f"{mean(clicks(c)):8.2f}   by block " + " ".join(f"{v:.1f}" for v in clicks(c)) + retries)
    print("best topic's clicks per 100:", round(100 * abs(mean(r["level"] for w, r in seen.items() if w[0] == "clicks")), 1),
          "steps per block:", [PLACES["clicks", b].domain.n_steps for b in range(N_CLICK_BLOCKS)])

    ours = "doubting"
    rows = [compare("H1 links: doubting - linucb", links(ours, ZONES), links("linucb", ZONES)),
            compare("H2 links: doubting - moving_average", links(ours, ZONES), links("moving_average", ZONES)),
            compare("H3 links a-d: doubting - no_drift", links(ours, "abcd"), links("no_drift", "abcd")),
            compare("H5 clicks: doubting - no_drift", clicks(ours), clicks("no_drift"))]
    rows += [compare(f"links: doubting - {c}", links(ours, ZONES), links(c, ZONES))
             for c in ("linucb_away", "window_linucb", "change_detecting")]
    rows += [compare(f"clicks: doubting - {c}", clicks(ours), clicks(c))
             for c in ("linucb", "linucb_away", "window_linucb", "change_detecting", "moving_average")]
    print("\n=== comparisons (Holm over all lines) ===")
    print_family(rows)

    print("\n=== the same in percent of the best link's latency [95% CI] ===")
    for name, zones, c in (("H4 zones e, f: doubting - no_drift", "ef", "no_drift"), ("zones a-d: doubting - no_drift", "abcd", "no_drift"),
                           ("all: doubting - linucb", ZONES, "linucb"), ("all: doubting - moving_average", ZONES, "moving_average"),
                           ("all: doubting - change_detecting", ZONES, "change_detecting")):
        t = compare_paired(links(ours, zones), links(c, zones))
        print(f"{name:<40}" + "{:+.2f}% [{:+.2f}, {:+.2f}]".format(*(100 * v / level[zones] for v in (t.mean_difference, t.low, t.high))))


if __name__ == "__main__":
    main()
