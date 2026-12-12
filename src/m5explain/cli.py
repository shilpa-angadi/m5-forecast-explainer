"""Command line: backtest, explain a single forecast, or run the CI gate.

``m5explain backtest`` prints baseline-vs-model MASE and the faithfulness rate on the held-out window.
``m5explain explain`` forecasts one series' next day and prints a checked note. ``m5explain eval
--check`` is the gate: it fails unless the model beats the seasonal-naive baseline and the
explanations stay faithful above their floor.
"""

from __future__ import annotations

import typer

from m5explain.baseline import seasonal_naive_forecast
from m5explain.data import Dataset, generate_synthetic
from m5explain.eval import GateThresholds, check_gate, run_backtest
from m5explain.explain import Explainer
from m5explain.features import build_design
from m5explain.model import ForecastModel

app = typer.Typer(add_completion=False, help="M5-structured demand forecasting with checked explanations.")

# Gate floors sit below the measured numbers (see evals/results.md); the model-beats-baseline check is
# unconditional. A change that regresses accuracy or explanation faithfulness fails CI.
GATE = GateThresholds(max_model_mase=1.0, min_faithful_rate=0.55)


@app.command()
def backtest() -> None:
    """Score the model and the seasonal-naive baseline on the held-out window."""
    typer.echo(run_backtest().as_row())


@app.command(name="eval")
def run(check: bool = False) -> None:
    """Backtest; with --check, gate on accuracy and explanation faithfulness."""
    report = run_backtest()
    typer.echo(report.as_row())
    if check:
        failures = check_gate(report, GATE)
        if failures:
            for failure in failures:
                typer.echo(f"FAIL  {failure}")
            raise typer.Exit(code=1)
        typer.echo("gate passed")


@app.command()
def explain(item: str | None = None, store: str | None = None) -> None:
    """Forecast one series' next day and print a faithfulness-checked note."""
    ds = generate_synthetic()
    idx = _find_series(ds, item, store)
    design = build_design(ds)
    train_end = ds.n_days - 1
    is_test = design.day >= train_end
    model = ForecastModel(design.feature_names).fit(design.x[~is_test], design.y[~is_test])
    explainer = Explainer(model, design.x[~is_test])

    mask = (design.series_idx == idx) & (design.day == ds.n_days - 1)
    x_row = design.x[mask][0]
    last_week = float(seasonal_naive_forecast(ds, design.day[mask], design.series_idx[mask])[0])
    result = explainer.explain(x_row, last_week)

    series = ds.series[idx]
    typer.echo(f"item {series.item_id}  store {series.store_id}")
    typer.echo(result.note)
    for driver in result.drivers:
        mark = "faithful" if driver.faithful else "withheld "
        typer.echo(
            f"  [{mark}] {driver.feature:16} surrogate={driver.contribution:+6.2f}  "
            f"model_effect={driver.true_effect:+6.2f}"
        )


def _find_series(ds: Dataset, item: str | None, store: str | None) -> int:
    for i, s in enumerate(ds.series):
        if (item is None or item in s.item_id) and (store is None or store == s.store_id):
            return i
    msg = f"no series matches item={item!r} store={store!r}"
    raise typer.BadParameter(msg)


if __name__ == "__main__":
    app()
