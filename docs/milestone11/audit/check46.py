"""Milestone 11: checks on experiment 46 that share as little code with it as possible.

`rivals`: the estimate, standard error, noise level and random draws of the rivals, against direct matrix formulas written here from the
definitions (Kim and Tewari 2020, as described by Werge et al. 2026).
`statistics`: per-unit scores (output/units_*.json, own draws per world, five replicates) under other tests than the project's:
paired t, Wilcoxon signed rank, bias-corrected bootstrap, and leaving out each unit. Needs numpy.

Run: PYTHONPATH=. python docs/milestone11/audit/check46.py
"""
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from experiments.exp46_randomised_rivals.rivals import RandomisedLinear
from transintelligence.evaluation import compare_paired

OUTPUT = Path("experiments/exp46_randomised_rivals/output")
Z = NormalDist()


def rivals() -> None:
    rng, worst = np.random.default_rng(0), 0.0
    for g, a in ((0.98, 1.0), (0.995, 0.5)):
        bandit = RandomisedLinear("abc", g, a, False, 0)
        rows, errors = [], []
        for t in range(400):
            x, action = rng.normal(), "abc"[rng.integers(3)]
            y = float("abc".index(action) + 0.5 * x + rng.normal())

            def direct(arm, z):
                past = [(s, r) for s, r in enumerate(rows) if r[1] == arm]
                n = len(rows)
                w = np.array([g ** (n - 1 - s) for s, _ in past])
                X = np.array([[1.0, r[0]] for _, r in past]).reshape(-1, 2)
                Y = np.array([r[2] for _, r in past])
                ridge = 0.1 * np.eye(2)
                inverse = np.linalg.inv(X.T @ (w[:, None] * X) + ridge)
                v = inverse @ np.array([1.0, z])
                return float(v @ (X.T @ (w * Y))), math.sqrt(float(v @ (X.T @ (w[:, None] ** 2 * X) + ridge) @ v))

            if t % 20 == 0:
                for arm in "abc":
                    ours, reference = bandit._estimate(arm, x), direct(arm, x)
                    worst = max(worst, abs(ours[0] - reference[0]), abs(ours[1] - reference[1]))
            errors.append(y - direct(action, x)[0])
            rows.append((x, action, y))
            bandit.observe(x, action, y)
        w = np.array([g ** (len(errors) - 1 - s) for s in range(len(errors))])
        worst = max(worst, abs(math.sqrt(bandit.squares / bandit.weight) - math.sqrt(w @ np.square(errors) / w.sum())))
        for shared in (False, True):
            bandit.shared, seen = shared, []
            bandit.choose(0.3, lambda low, high: seen.append(low) or low)
            for _ in range(20000 - 1):
                bandit.choose(0.3, lambda low, high: seen.append(low) or low)
            draws = np.array(seen).reshape(-1, 3)
            mean, error = zip(*(direct(arm, 0.3) for arm in "abc"))
            noise = a * math.sqrt(bandit.squares / bandit.weight)
            z = (draws - np.array(mean)) / (noise * np.array(error))
            print(f"discount {g}, spread {a}, {'shared' if shared else 'own   '}: standardised draws have mean {np.round(z.mean(0), 3)}, sd {np.round(z.std(0), 3)}, "
                  f"correlation between actions {np.corrcoef(z.T)[0, 1]:+.3f}")
    print(f"largest difference between the project's estimate, error or noise level and the direct formula: {worst:.1e}\n")


def t_test(d: np.ndarray) -> float:
    n, t = len(d), abs(d.mean()) / (d.std(ddof=1) / math.sqrt(len(d)))
    grid = np.linspace(0, t, 20001)  # Student's density, integrated
    density = math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2)) / math.sqrt((n - 1) * math.pi) * (1 + grid ** 2 / (n - 1)) ** (-n / 2)
    return max(1 - 2 * float(((density[1:] + density[:-1]) / 2 * np.diff(grid)).sum()), 0.0)


def wilcoxon(d: np.ndarray) -> float:
    n, ranks = len(d), np.argsort(np.argsort(abs(d))) + 1
    counts = np.array([1.0])
    for r in range(1, n + 1):  # exact null distribution of the rank sum
        counts = np.concatenate([counts, np.zeros(r)]) + np.concatenate([np.zeros(r), counts])
    p = counts / counts.sum()
    w = int(min(ranks[d > 0].sum(), ranks[d < 0].sum()))
    return min(1.0, 2 * float(p[:w + 1].sum()))


def bca(d: np.ndarray) -> tuple[float, float]:
    rng, n = np.random.default_rng(1), len(d)
    boots = np.sort(d[rng.integers(0, n, (20000, n))].mean(1))
    share = (boots < d.mean()).mean()
    z0 = Z.inv_cdf(min(max(share, 1e-6), 1 - 1e-6))
    jack = (d.sum() - d) / (n - 1)
    c = jack.mean() - jack
    accel = (c ** 3).sum() / (6 * (c ** 2).sum() ** 1.5)
    ends = [Z.cdf(z0 + (z0 + q) / (1 - accel * (z0 + q))) for q in (-1.959964, 1.959964)]
    return tuple(boots[min(int(e * len(boots)), len(boots) - 1)] for e in ends)


def statistics() -> None:
    print("ours minus rival, % of the rival's regret. p-values are not adjusted here; tests are two-sided.")
    print(f"{'arena, rival':<34}{'units':>6}{'diff':>8}{'BCa 95%':>18}{'t':>9}{'Wilcoxon':>10}{'sign flips':>11}{'units lost':>11}{'leave one out':>18}{'replicates':>18}")
    for path in sorted(OUTPUT.glob("units_*.json")):
        data = json.loads(path.read_text())
        ours = np.array(data["floored"])
        for name, scores in data.items():
            if name in ("units", "floored"):
                continue
            each = np.atleast_2d(np.array(scores))
            rival = each.mean(0)
            d, base = ours - rival, rival.mean() / 100
            low, high = bca(d)
            left = (d.sum() - d) / (len(d) - 1) / ((rival.sum() - rival) / (len(d) - 1)) * 100
            runs = [(ours - r).mean() / r.mean() * 100 for r in each]
            print(f"{path.stem[6:] + ', ' + name:<34}{len(d):>6}{d.mean() / base:>8.1f}{f'[{low / base:.0f}, {high / base:.0f}]':>18}{t_test(d):>9.4f}{wilcoxon(d):>10.4f}"
                  f"{compare_paired(ours.tolist(), rival.tolist()).p_value:>11.4f}{int((d > 0).sum()):>11}{f'{left.min():.0f} to {left.max():.0f}':>18}{f'{min(runs):.0f} to {max(runs):.0f}':>18}")


if __name__ == "__main__":
    rivals()
    statistics()
