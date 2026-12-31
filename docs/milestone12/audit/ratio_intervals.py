"""The paper divides a bootstrapped difference by the rival's fixed mean, so an interval can pass -100%, which no ratio of regrets can.
Here numerator and denominator are resampled together. Units saved by experiment 46; reads files only.

Run: python docs/milestone12/audit/ratio_intervals.py
"""
import json
import random
from pathlib import Path
from statistics import mean

O = next((Path(__file__).resolve().parents[3] / "experiments").glob("exp46_*")) / "output"


def main() -> None:
    for arena in ("domains", "routes42", "routes43", "atlas"):
        d = json.loads((O / f"units_{arena}.json").read_text())
        ours, n = d["floored"], len(d["units"])
        rng = random.Random(0)
        picks = [[rng.randrange(n) for _ in range(n)] for _ in range(4000)]
        for rival, theirs in d.items():
            if rival in ("units", "floored"):
                continue
            if isinstance(theirs[0], list) or len(theirs) != n:  # five runs of a randomised rival: average them
                theirs = [mean(x) for x in (theirs if len(theirs) == n else zip(*theirs))]
            point = 100 * (mean(ours) / mean(theirs) - 1)
            both = sorted(100 * (sum(ours[i] for i in p) / sum(theirs[i] for i in p) - 1) for p in picks)
            fixed = sorted(100 * sum(ours[i] - theirs[i] for i in p) / n / mean(theirs) for p in picks)
            print(f"{arena:<9}{rival:<20}{point:7.1f}%  as in the paper [{fixed[100]:7.1f}, {fixed[3899]:6.1f}]   ratio [{both[100]:6.1f}, {both[3899]:6.1f}]")


if __name__ == "__main__":
    main()
