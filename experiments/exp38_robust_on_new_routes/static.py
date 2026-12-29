"""After the fact, not planned: never learn, and keep the route that was
best in the first ten days. Regret in % of the best route's latency.

Run: PYTHONPATH=. python experiments/exp38_robust_on_new_routes/static.py REGIONS_DIR
"""
import sys
from statistics import mean

from experiments.exp38_robust_on_new_routes.data import PAIRS, load


def main() -> None:
    table = {}
    for name, shortlist, blocks in load(sys.argv[1]):
        kept, per_block = shortlist[0], []
        for here in blocks.values():
            levels = here.domain.levels
            best = [min(v) for v in zip(*levels.values())]
            per_block.append(100 * (sum(levels[kept]) - sum(best)) / sum(best))
        table[name] = mean(per_block)
        print(f"{name:<20}{kept:<14}{mean(per_block):7.3f}   by block " + " ".join(f"{v:.2f}" for v in per_block), flush=True)
    print(f"mean of the six pairs {mean(table[f'{a}-{b}'] for a, b in PAIRS):.3f}, of the zones {mean(v for k, v in table.items() if k.startswith('zone')):.3f}")


if __name__ == "__main__":
    main()
