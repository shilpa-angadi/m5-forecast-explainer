import numpy as np

from m5explain.data import generate_synthetic
from m5explain.features import FEATURE_NAMES, MIN_HISTORY, build_design


def test_design_shapes_and_feature_count() -> None:
    ds = generate_synthetic(n_items=4, n_days=80)
    d = build_design(ds)
    assert d.x.shape[1] == len(FEATURE_NAMES)
    assert d.x.shape[0] == d.y.shape[0] == d.series_idx.shape[0] == d.day.shape[0]
    assert (d.day >= MIN_HISTORY).all()


def test_features_do_not_leak_the_target_day() -> None:
    # The feature row for (series, t) must depend only on data strictly before t. Prove it: mutate
    # the target day's sales to a wild value and confirm the same row's features are unchanged.
    ds = generate_synthetic(n_items=2, n_days=80)
    before = build_design(ds)
    i = 100
    s_idx, t = int(before.series_idx[i]), int(before.day[i])
    row_before = before.x[i].copy()

    ds.series[s_idx].sales[t] = 99999.0
    after = build_design(ds)
    j = int(np.nonzero((after.series_idx == s_idx) & (after.day == t))[0][0])
    assert np.array_equal(row_before, after.x[j])
