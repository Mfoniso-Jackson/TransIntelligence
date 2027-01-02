"""Forecasts of the next seven days. Every method gets the same thing: sales up to yesterday on days without a sell-out, and, where its name
says so, the price and holiday calendar of past days and of the week ahead (a shop plans its own discounts)."""
from __future__ import annotations

import logging
import warnings

import numpy as np

HORIZON = 7


def same_day_last_week(past, ahead):
    result = []
    for day in ahead["day"]:
        same = past["sold"][(past["day"] % 7) == day % 7]
        result.append(same[-1] if len(same) else past["sold"][-1])
    return np.array(result)


def average(days):
    def forecast(past, ahead):
        recent = past["day"] >= ahead["day"][0] - days
        return np.full(len(ahead["day"]), (past["sold"][recent] if recent.any() else past["sold"][-5:]).mean())
    return forecast


def average_with(days, *parts, memory=182):
    """The average of the last `days`, times how this shop usually differs on such a weekday or at such a price. A spreadsheet can do it."""
    def forecast(past, ahead):
        groups = {"weekday": lambda x: x["day"] % 7, "price": lambda x: np.digitize(x["price"], [0.75, 0.9, 0.97])}
        use = past["day"] >= ahead["day"][0] - memory
        day, sold = past["day"][use], past["sold"][use]
        factor_past, factor_ahead = np.ones(len(day)), np.ones(len(ahead["day"]))
        for part in parts:
            here, there = groups[part]({k: v[use] for k, v in past.items()}), groups[part](ahead)
            level = sold / factor_past
            for g in np.unique(np.concatenate([here, there])):
                own = level[here == g]
                f = (own.sum() + 5 * level.mean()) / (len(own) + 5) / max(level.mean(), 1e-9)  # five ordinary days as a brake on thin groups
                factor_past[here == g] *= max(f, 0.05)
                factor_ahead[there == g] *= max(f, 0.05)
        recent = day >= ahead["day"][0] - days
        recent = recent if recent.any() else np.arange(len(day)) >= len(day) - 5
        return sold[recent].sum() / factor_past[recent].sum() * factor_ahead
    return forecast


def prophet(extras=(), memory=None, **settings):
    def forecast(past, ahead):
        import pandas as pd
        for name in ("cmdstanpy", "prophet", "prophet.plot"):
            logging.getLogger(name).setLevel(logging.CRITICAL)
        warnings.filterwarnings("ignore")
        from prophet import Prophet
        if memory:
            use = past["day"] >= ahead["day"][0] - memory
            past = {k: v[use] for k, v in past.items()} if use.sum() >= 30 else past
        frame = lambda x: pd.DataFrame({"ds": pd.to_datetime(x["day"], unit="D"), **{e: x[e].astype(float) for e in extras}})
        model = Prophet(uncertainty_samples=0, **settings)
        for e in extras:
            model.add_regressor(e)
        model.fit(frame(past).assign(y=past["sold"]))
        return np.maximum(model.predict(frame(ahead))["yhat"].to_numpy(), 0.0)
    return forecast


def ets(past, ahead):
    """AutoETS of Nixtla's statsforecast, weekly season. It needs a value for every day, so days with a sell-out get the last known value of that weekday."""
    from statsforecast.models import AutoETS
    known = dict(zip(past["day"].tolist(), past["sold"]))
    series = []
    for d in range(past["day"][0], ahead["day"][0]):
        series.append(known.get(d, series[-7] if len(series) >= 7 else past["sold"][:7].mean()))
    out = AutoETS(season_length=7).forecast(np.array(series, dtype=float), h=int(ahead["day"][-1] - ahead["day"][0]) + 1)["mean"]
    return np.maximum(out[ahead["day"] - ahead["day"][0]], 0.0)


SIMPLE = {"same day last week": same_day_last_week, **{f"average of {d} days": average(d) for d in (7, 14, 28, 56)},
          **{f"average of {d} days, weekday": average_with(d, "weekday") for d in (7, 14, 28)}}
SIMPLE_PRICE = {f"average of {d} days, weekday and price": average_with(d, "price", "weekday") for d in (7, 14, 28)}
TOOL = {"Prophet as installed": prophet(), "AutoETS": ets}
P = ("price", "holiday")
TOOL_PRICE = {
    "Prophet, price and holidays, flexibility 0.5": prophet(P, seasonality_mode="multiplicative", changepoint_prior_scale=0.5),
    "the same, trend may bend until the end": prophet(P, seasonality_mode="multiplicative", changepoint_prior_scale=0.5, changepoint_range=0.97),
    "the same, no yearly pattern": prophet(P, seasonality_mode="multiplicative", changepoint_prior_scale=0.5, changepoint_range=0.97, yearly_seasonality=False),
    "the same, no yearly pattern, flexibility 5": prophet(P, seasonality_mode="multiplicative", changepoint_prior_scale=5.0, changepoint_range=0.97, yearly_seasonality=False),
    "the same, no yearly pattern, last 120 days": prophet(P, 120, seasonality_mode="multiplicative", changepoint_prior_scale=0.5, changepoint_range=0.97, yearly_seasonality=False),
    "the same, no yearly pattern, last 120 days, no price": prophet((), 120, changepoint_prior_scale=0.5, changepoint_range=0.97, yearly_seasonality=False),
}
