import pytest

from m5explain.cli import GATE
from m5explain.eval import check_gate, run_backtest


@pytest.fixture(scope="module")
def report() -> object:
    return run_backtest()


def test_model_beats_the_seasonal_naive_baseline(report) -> None:  # type: ignore[no-untyped-def]
    assert report.model_mase < report.baseline_mase


def test_model_mase_is_sub_one_and_pinned(report) -> None:  # type: ignore[no-untyped-def]
    assert report.model_mase < 1.0
    assert report.model_mase == pytest.approx(0.838, abs=0.03)


def test_faithfulness_rate_is_pinned(report) -> None:  # type: ignore[no-untyped-def]
    assert report.faithful_rate == pytest.approx(0.62, abs=0.05)


def test_gate_passes(report) -> None:  # type: ignore[no-untyped-def]
    assert check_gate(report, GATE) == []
