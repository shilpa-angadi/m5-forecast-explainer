"""Feature construction for one-step-ahead forecasting.

For each (series, day ``t``) the target is that day's sales and every feature is known strictly before
it: lagged and rolling sales up to ``t-1``, and the calendar and price for ``t`` (both known ahead of
time in retail). Nothing at or after ``t`` leaks into its own features, so a model scored on a later
window is scored honestly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from m5explain.data import Dataset

FEATURE_NAMES: tuple[str, ...] = (
    "lag_7",
    "lag_28",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_7",
    "dow",
    "month",
    "snap",
    "sell_price",
    "price_ratio_28",
    "trend",
)

MIN_HISTORY = 28


@dataclass(frozen=True, slots=True)
class Design:
    x: NDArray[np.float64]  # (n_samples, n_features)
    y: NDArray[np.float64]  # (n_samples,)
    series_idx: NDArray[np.int64]
    day: NDArray[np.int64]
    feature_names: tuple[str, ...]


def _row(dataset: Dataset, s_idx: int, t: int) -> list[float]:
    s = dataset.series[s_idx]
    cal = dataset.calendar
    sales = s.sales
    price = s.sell_price
    # Real M5 leaves sell_price NaN for weeks a product was not on sale. sell_price is kept NaN
    # (the gradient-boosting model handles missing values natively); price_ratio is made finite so
    # it never injects NaN into the linear surrogate used for explanations.
    recent_price = price[t - MIN_HISTORY : t]
    finite = recent_price[~np.isnan(recent_price)]
    price_ref = float(finite.mean()) if finite.size else float(price[t])
    pt = float(price[t])
    valid = price_ref and not np.isnan(price_ref) and not np.isnan(pt)
    price_ratio = float(pt / price_ref) if valid else 1.0
    return [
        float(sales[t - 7]),
        float(sales[t - 28]),
        float(np.mean(sales[t - 7 : t])),
        float(np.mean(sales[t - 28 : t])),
        float(np.std(sales[t - 7 : t])),
        float(cal.dow[t]),
        float(cal.month[t]),
        float(cal.snap[t]),
        float(price[t]),
        price_ratio,
        float(t / dataset.n_days),
    ]


def build_design(dataset: Dataset, day_start: int = MIN_HISTORY, day_end: int | None = None) -> Design:
    """Build the (X, y) design for every valid (series, day) in ``[day_start, day_end)``."""
    end = dataset.n_days if day_end is None else day_end
    start = max(day_start, MIN_HISTORY)
    rows: list[list[float]] = []
    ys: list[float] = []
    s_ids: list[int] = []
    days: list[int] = []
    for s_idx, s in enumerate(dataset.series):
        for t in range(start, end):
            rows.append(_row(dataset, s_idx, t))
            ys.append(float(s.sales[t]))
            s_ids.append(s_idx)
            days.append(t)
    return Design(
        x=np.array(rows, dtype=np.float64),
        y=np.array(ys, dtype=np.float64),
        series_idx=np.array(s_ids, dtype=np.int64),
        day=np.array(days, dtype=np.int64),
        feature_names=FEATURE_NAMES,
    )
