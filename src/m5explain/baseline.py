"""The seasonal-naive baseline and the MASE scale it defines.

Seasonal-naive says day ``t`` equals day ``t-7`` (same weekday, last week). It is the reference every
model number is quoted against. MASE (mean absolute scaled error) divides a forecast's test error by
the seasonal-naive method's average one-step error *on the training window*: MASE < 1 means the
forecast beat seasonal-naive on the test set; the baseline itself sits at roughly 1.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from m5explain.data import Dataset

SEASON = 7


def seasonal_naive_forecast(
    dataset: Dataset, day: NDArray[np.int64], series_idx: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Seasonal-naive prediction (sales 7 days earlier) for each (series, day) sample."""
    out = np.empty(day.shape[0], dtype=np.float64)
    for i in range(day.shape[0]):
        s = dataset.series[int(series_idx[i])]
        out[i] = float(s.sales[int(day[i]) - SEASON])
    return out


def mase_scale(dataset: Dataset, train_end: int) -> float:
    """Mean absolute seasonal-naive error on the training window — the MASE denominator (pooled)."""
    errors: list[float] = []
    for s in dataset.series:
        train = s.sales[:train_end]
        if train.shape[0] > SEASON:
            errors.append(float(np.mean(np.abs(train[SEASON:] - train[:-SEASON]))))
    scale = float(np.mean(errors)) if errors else 0.0
    return scale if scale > 0 else 1.0
