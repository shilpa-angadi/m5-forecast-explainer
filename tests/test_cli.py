"""The CLI's --data flag routes the real M5 CSVs into the backtest."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from m5explain import cli
from m5explain.data import Dataset

runner = CliRunner()


def _write_m5(d: Path) -> None:
    (d / "calendar.csv").write_text(
        "date,wm_yr_wk,weekday,wday,month,year,d,snap_CA\n"
        "2011-01-29,11101,Saturday,1,1,2011,d_1,0\n"
        "2011-01-30,11101,Sunday,2,1,2011,d_2,1\n"
        "2011-01-31,11101,Monday,3,1,2011,d_3,0\n"
    )
    (d / "sell_prices.csv").write_text("store_id,item_id,wm_yr_wk,sell_price\nCA_1,FOODS_1_001,11101,2.50\n")
    (d / "sales_train_validation.csv").write_text(
        "id,item_id,dept_id,cat_id,store_id,state_id,d_1,d_2,d_3\n"
        "FOODS_1_001_CA_1_validation,FOODS_1_001,FOODS_1,FOODS,CA_1,CA,3,0,5\n"
    )


def test_backtest_data_flag_loads_real_csvs(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, Dataset | None] = {}

    def fake_run_backtest(dataset: Dataset | None = None):
        captured["ds"] = dataset

        class _R:
            def as_row(self) -> str:
                return "ok"

        return _R()

    monkeypatch.setattr(cli, "run_backtest", fake_run_backtest)
    _write_m5(tmp_path)

    result = runner.invoke(cli.app, ["backtest", "--data", str(tmp_path)])
    assert result.exit_code == 0
    # the dataset passed came from load_m5 (3 days), not the 420-day synthetic default
    assert captured["ds"] is not None
    assert captured["ds"].n_days == 3
    assert captured["ds"].series[0].item_id == "FOODS_1_001"


def test_backtest_without_data_uses_synthetic(monkeypatch) -> None:
    captured: dict[str, Dataset | None] = {"ds": object()}  # type: ignore[dict-item]

    def fake_run_backtest(dataset: Dataset | None = None):
        captured["ds"] = dataset

        class _R:
            def as_row(self) -> str:
                return "ok"

        return _R()

    monkeypatch.setattr(cli, "run_backtest", fake_run_backtest)
    result = runner.invoke(cli.app, ["backtest"])
    assert result.exit_code == 0
    assert captured["ds"] is None  # None -> run_backtest falls back to synthetic
