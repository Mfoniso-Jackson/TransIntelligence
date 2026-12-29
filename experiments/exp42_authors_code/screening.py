"""Experiment 42: a look at the first ten days only. The design was already committed.

Run: PYTHONPATH=. python experiments/exp42_authors_code/screening.py REGIONS_DIR
"""
import sys

from experiments.exp38_robust_on_new_routes.data import routes
from experiments.exp38_robust_on_new_routes.screening import early, show
from experiments.exp42_authors_code.data import ENDS, PAIRS, links

if __name__ == "__main__":
    found = links(sys.argv[1])
    print("links per end:", {e: sum(k[0] == e for k in found) for e in ENDS})
    start = min(min(v) for v in found.values())
    first = {k: early(v, start) for k, v in found.items()}
    for a, b in PAIRS:
        show(f"{a}-{b}", routes(first, a, b), start)
