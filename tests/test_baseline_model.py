import numpy as np

from m5explain.baseline import SEASON, mase_scale, seasonal_naive_forecast
from m5explain.data import generate_synthetic
from m5explain.features import FEATURE_NAMES, build_design
from m5explain.model import ForecastModel


def test_seasonal_naive_is_the_lag_7_value() -> None:
    ds = generate_synthetic(n_items=2, n_days=60)
    day = np.array([30, 40], dtype=np.int64)
    series_idx = np.array([0, 1], dtype=np.int64)
    out = seasonal_naive_forecast(ds, day, series_idx)
    assert out[0] == ds.series[0].sales[30 - SEASON]
    assert out[1] == ds.series[1].sales[40 - SEASON]


def test_mase_scale_is_positive() -> None:
    ds = generate_synthetic(n_items=3, n_days=100)
    assert mase_scale(ds, train_end=80) > 0


def test_model_predicts_nonnegative() -> None:
    ds = generate_synthetic(n_items=5, n_days=120)
    d = build_design(ds)
    model = ForecastModel(FEATURE_NAMES).fit(d.x, d.y)
    pred = model.predict(d.x[:10])
    assert pred.shape == (10,)
    assert (pred >= 0).all()
