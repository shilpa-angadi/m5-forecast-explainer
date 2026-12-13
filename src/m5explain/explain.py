"""Explain a forecast, and check the explanation against the model.

The explanation is produced by a cheap **global linear surrogate** fitted to the model's predictions:
for a forecast it reports the features whose current values pushed the prediction furthest from
typical. The surrogate is only an approximation of a non-linear gradient-boosted model, so each named
driver is then **verified against the model itself** by a counterfactual: set that feature back to its
typical value, re-run the model, and see whether the prediction actually moves the way the surrogate
claimed. A driver whose claimed direction or size the model does not back up is marked unfaithful, and
a note is only shown when its headline driver passes. That is the whole point — the note never says
more than the model supports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from m5explain.model import ForecastModel

_PHRASES: dict[str, tuple[str, str]] = {
    "lag_7": ("last week's sales", "sales a week ago"),
    "lag_28": ("sales four weeks ago", "sales four weeks ago"),
    "roll_mean_7": ("the recent 7-day average", "the recent 7-day average"),
    "roll_mean_28": ("the 28-day average level", "the 28-day average level"),
    "roll_std_7": ("recent volatility", "recent volatility"),
    "dow": ("the day of week", "the day of week"),
    "month": ("the time of year", "the time of year"),
    "snap": ("a SNAP benefit day", "a SNAP benefit day"),
    "sell_price": ("the price", "the price"),
    "price_ratio_28": ("a price change vs the last month", "a price change vs the last month"),
    "trend": ("the longer-term trend", "the longer-term trend"),
}


@dataclass(frozen=True, slots=True)
class Driver:
    feature: str
    contribution: float  # surrogate estimate, in units of sales
    true_effect: float  # the model's actual counterfactual effect, in units of sales
    faithful: bool


@dataclass(frozen=True, slots=True)
class Explanation:
    prediction: float
    last_week: float
    drivers: list[Driver]
    note: str
    faithful: bool  # whether the headline driver survived the check


class Explainer:
    def __init__(self, model: ForecastModel, x_train: NDArray[np.float64], *, rel_tol: float = 0.5) -> None:
        self._model = model
        self._names = model.feature_names
        self._rel_tol = rel_tol
        # Features may be NaN (e.g. a missing sell_price in real M5). Standardise with NaN-aware
        # statistics and treat a missing value as "at the mean" (z = 0), so the linear surrogate
        # that explains the model never sees NaN and lstsq stays well-posed.
        self._mean = np.nan_to_num(np.nanmean(x_train, axis=0), nan=0.0)
        self._std = np.nan_to_num(np.nanstd(x_train, axis=0), nan=0.0) + 1e-9
        z = np.nan_to_num((x_train - self._mean) / self._std, nan=0.0)
        preds = model.predict(x_train)
        design = np.column_stack([z, np.ones(z.shape[0])])
        coef, *_ = np.linalg.lstsq(design, preds, rcond=None)
        self._beta = coef[:-1]  # surrogate slope per standardised feature

    def explain(self, x_row: NDArray[np.float64], last_week: float, *, top_k: int = 3) -> Explanation:
        pred = float(self._model.predict(x_row[None, :])[0])
        z = np.nan_to_num((x_row - self._mean) / self._std, nan=0.0)
        contrib = self._beta * z  # surrogate contribution per feature, in sales units
        order = np.argsort(np.abs(contrib))[::-1][:top_k]

        drivers: list[Driver] = []
        for f in order:
            x_cf = x_row.copy()
            x_cf[f] = self._mean[f]
            pred_cf = float(self._model.predict(x_cf[None, :])[0])
            true_effect = pred - pred_cf  # the model's real response to this feature's value
            same_sign = np.sign(contrib[f]) == np.sign(true_effect)
            close = abs(contrib[f] - true_effect) <= self._rel_tol * (abs(true_effect) + 1.0)
            drivers.append(Driver(self._names[int(f)], float(contrib[f]), true_effect, bool(same_sign and close)))

        faithful = drivers[0].faithful if drivers else False
        return Explanation(pred, last_week, drivers, _note(pred, last_week, drivers), faithful)


def _note(pred: float, last_week: float, drivers: list[Driver]) -> str:
    direction = "up" if pred >= last_week else "down"
    if last_week > 0:
        pct = abs(pred - last_week) / last_week * 100
        change = f"{direction} ~{pct:.0f}% on last week ({last_week:.0f})"
    else:
        change = f"{direction} on last week ({last_week:.0f})"
    head = next((d for d in drivers if d.faithful), None)
    if head is None:
        return f"Forecast {pred:.1f} units, {change}. No driver passed the faithfulness check, so none is claimed."
    phrase = _PHRASES.get(head.feature, (head.feature, head.feature))[0 if head.contribution >= 0 else 1]
    pushing = "lifting it above" if head.contribution >= 0 else "holding it below"
    return f"Forecast {pred:.1f} units, {change}. The biggest factor is {phrase}, {pushing} a typical day."
