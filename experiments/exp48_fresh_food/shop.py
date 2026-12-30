"""Ordering one product for one day, many products side by side.

Each morning a rule names an order for every series. In the evening it is told what was sold and whether that was everything:
never what was missed. Quantities are in units of the mean demand of the warm-up, whose 28 days are known in full to everybody.

Money: a unit sold brings 1, a unit ordered costs 1 - r. Profit is what a shop sees: min(demand, order) - (1 - r) * order.
Cost, for scoring, is what it falls short of a perfect order: r per unit missed and 1 - r per unit left over.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from experiments.exp48_fresh_food.data import WARMUP

GRID = np.geomspace(0.25, 4.0, 12)


def profit(demand, order, r: float):
    return np.minimum(demand, order) - (1 - r) * order


def cost(demand, order, r: float):
    return r * np.maximum(demand - order, 0) + (1 - r) * np.maximum(order - demand, 0)


def nearest(order: np.ndarray) -> np.ndarray:
    """The nearest order of the grid, on a log scale."""
    return np.abs(np.log(np.maximum(order, 1e-9))[:, None] - np.log(GRID)).argmin(1)


class Shops:
    """Series of unequal length, one per row. The demand of days to come cannot be read from it."""

    def __init__(self, series: list[dict]) -> None:
        self.n = np.array([len(s["demand"]) for s in series])
        self.days = int(self.n.max())
        pad = lambda name: np.array([np.pad(s[name].astype(float), (0, self.days - len(s[name])), constant_values=np.nan) for s in series])  # noqa: E731
        self._demand = pad("demand")
        self.discount, self.weekday, self.holiday = pad("discount"), pad("weekday"), pad("holiday")
        self.today = WARMUP
        self.known = self._demand[:, :WARMUP].copy()

    def order(self, quantity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(sold, sold out) for today; then it is tomorrow. NaN where a series has ended."""
        demand = self._demand[:, self.today]
        self.today += 1
        return np.minimum(demand, quantity), demand >= quantity


class Rule(Protocol):
    def begin(self, shops: Shops, r: float) -> None: ...
    def order(self) -> np.ndarray: ...
    def learn(self, order: np.ndarray, sold: np.ndarray, out: np.ndarray) -> None: ...


def run(rule: Rule, series: list[dict], r: float, on_grid: bool = True) -> np.ndarray:
    """Orders, one row per series, from the first day after the warm-up; NaN after its end."""
    shops = Shops(series)
    rule.begin(shops, r)
    orders = np.full((len(series), shops.days - WARMUP), np.nan)
    for t in range(orders.shape[1]):
        q = np.asarray(rule.order(), float)
        if on_grid:
            q = GRID[nearest(q)]
        q = np.where(shops.n > shops.today, q, np.nan)
        orders[:, t] = q
        rule.learn(q, *shops.order(q))
    return orders


def score(orders: np.ndarray, series: list[dict], r: float) -> np.ndarray:
    """Mean cost per day of each series, in percent of its mean demand over those days."""
    result = []
    for q, s in zip(orders, series):
        d = s["demand"][WARMUP:]
        result.append(100 * cost(d, q[:len(d)], r).mean() / d.mean())
    return np.array(result)


def by_store(scores: np.ndarray, series: list[dict]) -> dict[int, float]:
    stores = np.array([s["store"] for s in series])
    return {int(k): float(scores[stores == k].mean()) for k in np.unique(stores)}


# -- what an evening tells about the orders of the grid -----------------

FEEDBACK = ("own", "smaller", "all", "guess 1.15", "guess 1.3", "guess 1.45", "guess 1.6")


def revealed(order: np.ndarray, sold: np.ndarray, out: np.ndarray, r: float, feedback: str) -> tuple[np.ndarray, np.ndarray]:
    """(which orders of the grid have a known profit, the profits). `own`: the one made. `smaller`: also all below it, whose profit is
    always known. `all`: also all above it, known only if something was left. The last is more, but not a fair sample:
    larger orders are then seen on quiet days only. `guess x`: all, taking demand on a sold-out day to have been x times the order."""
    if feedback not in FEEDBACK:
        raise ValueError(f"feedback is one of {FEEDBACK}")
    own = np.isclose(GRID, order[:, None])
    known = own if feedback == "own" else GRID <= order[:, None] * (1 + 1e-9)
    if feedback.startswith("guess"):
        demand = np.where(out, order * float(feedback.split()[1]), sold)
        known = np.repeat(~np.isnan(order)[:, None], len(GRID), 1)
        return known, np.where(known, profit(demand[:, None], GRID, r), 0.0)
    if feedback == "all":
        known = known | (~out & ~np.isnan(order))[:, None]
    return known, np.where(known, profit(sold[:, None], GRID, r), 0.0)
