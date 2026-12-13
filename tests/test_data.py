from pathlib import Path

import numpy as np

from m5explain.data import generate_synthetic, load_m5


def test_synthetic_is_deterministic() -> None:
    a = generate_synthetic(seed=0)
    b = generate_synthetic(seed=0)
    assert np.array_equal(a.series[0].sales, b.series[0].sales)
    c = generate_synthetic(seed=1)
    assert not np.array_equal(a.series[0].sales, c.series[0].sales)


def test_synthetic_schema() -> None:
    ds = generate_synthetic(n_items=6, n_days=100)
    assert ds.n_days == 100
    assert len(ds.series) == 6
    assert len(ds.calendar) == 100
    s = ds.series[0]
    assert s.sales.shape == (100,)
    assert s.sell_price.shape == (100,)
    assert (s.sales >= 0).all()


def test_load_m5_reads_the_real_schema(tmp_path: Path) -> None:
    (tmp_path / "calendar.csv").write_text(
        "date,wm_yr_wk,weekday,wday,month,year,d,snap_CA\n"
        "2011-01-29,11101,Saturday,1,1,2011,d_1,0\n"
        "2011-01-30,11101,Sunday,2,1,2011,d_2,1\n"
        "2011-01-31,11101,Monday,3,1,2011,d_3,0\n"
    )
    (tmp_path / "sell_prices.csv").write_text("store_id,item_id,wm_yr_wk,sell_price\nCA_1,FOODS_1_001,11101,2.50\n")
    (tmp_path / "sales_train_validation.csv").write_text(
        "id,item_id,dept_id,cat_id,store_id,state_id,d_1,d_2,d_3\n"
        "FOODS_1_001_CA_1_validation,FOODS_1_001,FOODS_1,FOODS,CA_1,CA,3,0,5\n"
        "HOBBIES_1_001_CA_1_validation,HOBBIES_1_001,HOBBIES_1,HOBBIES,CA_1,CA,1,2,0\n"
    )
    ds = load_m5(tmp_path)
    assert len(ds.series) == 2
    assert ds.n_days == 3
    assert list(ds.series[0].sales) == [3.0, 0.0, 5.0]
    assert ds.series[0].item_id == "FOODS_1_001"
    assert ds.series[0].sell_price[0] == 2.50
    assert list(ds.calendar.snap) == [0, 1, 0]


def test_sample_series_is_deterministic_subset() -> None:
    from m5explain.data import sample_series

    ds = generate_synthetic(n_items=20, n_days=100)
    a = sample_series(ds, 5, seed=0)
    b = sample_series(ds, 5, seed=0)
    assert len(a.series) == 5
    assert [s.item_id for s in a.series] == [s.item_id for s in b.series]  # deterministic
    c = sample_series(ds, 5, seed=1)
    assert [s.item_id for s in a.series] != [s.item_id for s in c.series]  # seed changes the draw
    assert a.calendar is ds.calendar  # same calendar
    assert sample_series(ds, 999, seed=0) is ds  # n >= count -> unchanged
