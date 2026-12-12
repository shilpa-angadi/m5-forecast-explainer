"""The held-out backtest and the CI gate.

Train on everything up to the last ``HORIZON`` days, forecast those days, and score the model and the
seasonal-naive baseline with MASE on that untouched window. Then explain a sample of the test
forecasts and measure what fraction have a headline driver the model's own counterfactual backs up —
the faithfulness rate. The gate fails the build unless the model beats the baseline *and* the
explanations stay faithful.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from m5explain.baseline import mase_scale, seasonal_naive_forecast
from m5explain.data import Dataset, generate_synthetic
from m5explain.explain import Explainer
from m5explain.features import build_design
from m5explain.model import ForecastModel

HORIZON = 28


@dataclass(frozen=True, slots=True)
class BacktestReport:
    n_series: int
    train_days: int
    test_days: int
    n_test_points: int
    baseline_mase: float
    model_mase: float
    mae_baseline: float
    mae_model: float
    faithful_rate: float
    n_explained: int

    def as_row(self) -> str:
        return (
            f"baseline MASE {self.baseline_mase:.3f}  model MASE {self.model_mase:.3f}  "
            f"faithful {self.faithful_rate:.3f}  "
            f"(series={self.n_series}, test_days={self.test_days}, test_pts={self.n_test_points}, "
            f"explained={self.n_explained})"
        )


def run_backtest(
    dataset: Dataset | None = None, *, horizon: int = HORIZON, faithful_sample: int = 300
) -> BacktestReport:
    ds = dataset if dataset is not None else generate_synthetic()
    train_end = ds.n_days - horizon

    design = build_design(ds)
    is_test = design.day >= train_end
    x_tr, y_tr = design.x[~is_test], design.y[~is_test]
    x_te, y_te = design.x[is_test], design.y[is_test]

    model = ForecastModel(design.feature_names).fit(x_tr, y_tr)
    pred_model = model.predict(x_te)
    pred_base = seasonal_naive_forecast(ds, design.day[is_test], design.series_idx[is_test])
    scale = mase_scale(ds, train_end)

    mae_model = float(np.mean(np.abs(pred_model - y_te)))
    mae_base = float(np.mean(np.abs(pred_base - y_te)))

    explainer = Explainer(model, x_tr)
    local = np.arange(x_te.shape[0])
    rng = np.random.default_rng(0)
    sample = local if local.size <= faithful_sample else rng.choice(local, faithful_sample, replace=False)
    faithful = sum(int(explainer.explain(x_te[i], float(pred_base[i])).faithful) for i in sample)

    return BacktestReport(
        n_series=len(ds.series),
        train_days=train_end,
        test_days=horizon,
        n_test_points=int(is_test.sum()),
        baseline_mase=round(mae_base / scale, 4),
        model_mase=round(mae_model / scale, 4),
        mae_baseline=round(mae_base, 4),
        mae_model=round(mae_model, 4),
        faithful_rate=round(faithful / sample.size, 4),
        n_explained=int(sample.size),
    )


@dataclass(frozen=True, slots=True)
class GateThresholds:
    max_model_mase: float
    min_faithful_rate: float


def check_gate(report: BacktestReport, gate: GateThresholds) -> list[str]:
    failures: list[str] = []
    if report.model_mase >= report.baseline_mase:
        failures.append(f"model MASE {report.model_mase:.3f} did not beat baseline {report.baseline_mase:.3f}")
    if report.model_mase > gate.max_model_mase:
        failures.append(f"model MASE {report.model_mase:.3f} > ceiling {gate.max_model_mase:.3f}")
    if report.faithful_rate < gate.min_faithful_rate:
        failures.append(f"faithfulness {report.faithful_rate:.3f} < floor {gate.min_faithful_rate:.3f}")
    return failures
