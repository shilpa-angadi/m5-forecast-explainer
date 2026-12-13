import numpy as np
import pytest

from m5explain.data import generate_synthetic
from m5explain.explain import Explainer
from m5explain.features import build_design
from m5explain.model import ForecastModel


@pytest.fixture(scope="module")
def fitted() -> tuple[Explainer, np.ndarray, np.ndarray]:
    ds = generate_synthetic(n_items=8, n_days=160)
    d = build_design(ds)
    model = ForecastModel(d.feature_names).fit(d.x, d.y)
    return Explainer(model, d.x), d.x, d.y


def test_faithful_driver_agrees_with_the_model_counterfactual(fitted: tuple[Explainer, np.ndarray, np.ndarray]) -> None:
    explainer, x, y = fitted
    result = explainer.explain(x[0], float(y[0]))
    for driver in result.drivers:
        if driver.faithful:
            assert np.sign(driver.contribution) == np.sign(driver.true_effect)


def test_faithful_flag_tracks_the_headline_driver(fitted: tuple[Explainer, np.ndarray, np.ndarray]) -> None:
    explainer, x, y = fitted
    result = explainer.explain(x[5], float(y[5]))
    assert result.faithful == (result.drivers[0].faithful if result.drivers else False)


def test_note_withholds_the_claim_when_headline_is_unfaithful(
    fitted: tuple[Explainer, np.ndarray, np.ndarray],
) -> None:
    explainer, x, y = fitted
    for i in range(x.shape[0]):
        result = explainer.explain(x[i], float(y[i]))
        if not result.faithful:
            assert "No driver passed" in result.note
            return
    pytest.skip("no unfaithful headline driver in this sample")


def test_explainer_handles_nan_features() -> None:
    # Real M5 leaves sell_price NaN for weeks a product was not on sale. Standardising with
    # NaN-aware stats must not crash lstsq, and explanations must stay finite. (Regression:
    # the first real-M5 run raised "SVD did not converge" from NaN in the surrogate.)
    ds = generate_synthetic(n_items=8, n_days=160)
    for s in ds.series[:3]:
        s.sell_price[:40] = np.nan  # a product introduced partway through, as in real M5
    d = build_design(ds)
    assert np.isnan(d.x).any()  # NaN really is present in the design (via sell_price)
    model = ForecastModel(d.feature_names).fit(d.x, d.y)
    explainer = Explainer(model, d.x)
    assert np.isfinite(explainer._beta).all()
    result = explainer.explain(d.x[0], float(d.y[0]))
    assert all(np.isfinite(dr.contribution) and np.isfinite(dr.true_effect) for dr in result.drivers)
