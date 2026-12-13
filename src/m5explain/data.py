"""The data layer: the M5 schema, a deterministic synthetic generator, and a real-M5 CSV loader.

A ``Dataset`` is a calendar plus a list of daily sales ``Series``. The synthetic generator builds data
with M5's structure — hierarchical items, a calendar with SNAP flags, sell prices, weekly and yearly
seasonality, promotions and intermittent zeros — so the whole pipeline runs offline and identically
on every machine. Crucially it bakes in signal a pure weekly-lag baseline *cannot* capture (a price
response, SNAP bumps, a slow trend), which is what gives the model something real to beat. ``load_m5``
reads the genuine Kaggle CSVs into the same structure.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Calendar:
    dow: NDArray[np.int64]  # day of week, 0=Mon .. 6=Sun
    month: NDArray[np.int64]  # 1..12
    snap: NDArray[np.int64]  # 1 on SNAP benefit days, else 0 (per state in real M5; one flag here)

    def __len__(self) -> int:
        return int(self.dow.shape[0])


@dataclass(frozen=True, slots=True)
class Series:
    item_id: str
    dept_id: str
    cat_id: str
    store_id: str
    state_id: str
    sales: NDArray[np.float64]  # length == len(calendar)
    sell_price: NDArray[np.float64]  # length == len(calendar)


@dataclass(frozen=True, slots=True)
class Dataset:
    calendar: Calendar
    series: list[Series]

    @property
    def n_days(self) -> int:
        return len(self.calendar)


def _calendar(n_days: int) -> Calendar:
    day = np.arange(n_days)
    dow = (day % 7).astype(np.int64)
    month = ((day // 30) % 12 + 1).astype(np.int64)
    snap = ((day % 31) < 10).astype(np.int64)  # ~first third of each ~month, as M5's SNAP windows
    return Calendar(dow=dow, month=month, snap=snap)


def generate_synthetic(n_items: int = 20, n_days: int = 420, seed: int = 0) -> Dataset:
    """A deterministic M5-shaped dataset. Same seed → identical data on every machine."""
    rng = np.random.default_rng(seed)
    cal = _calendar(n_days)
    day = np.arange(n_days)
    cats = ["FOODS", "HOUSEHOLD", "HOBBIES"]
    stores = ["CA_1", "CA_2", "TX_1"]
    weekly = {  # demand multiplier by day of week — weekends higher, a pattern lag-7 captures well
        0: 0.9,
        1: 0.85,
        2: 0.9,
        3: 1.0,
        4: 1.2,
        5: 1.5,
        6: 1.4,
    }
    weekly_mult = np.array([weekly[int(d)] for d in cal.dow])
    yearly = 1.0 + 0.15 * np.sin(2 * np.pi * day / 365.25)

    series: list[Series] = []
    for i in range(n_items):
        cat = cats[i % len(cats)]
        store = stores[(i // len(cats)) % len(stores)]
        base = float(rng.uniform(4.0, 30.0))
        trend = 1.0 + rng.uniform(-0.3, 0.6) * (day / n_days)  # slow drift lag-7 cannot see
        # Price: a base price with occasional promo dips; demand responds with an elasticity.
        price0 = float(rng.uniform(2.0, 9.0))
        price = np.full(n_days, price0)
        promo = rng.random(n_days) < 0.06
        price[promo] = price0 * rng.uniform(0.6, 0.8, size=int(promo.sum()))
        elasticity = float(rng.uniform(1.5, 3.0))
        price_effect = (price0 / price) ** elasticity  # lower price -> more demand
        snap_effect = 1.0 + 0.25 * cal.snap  # SNAP days lift food demand
        mean = base * weekly_mult * yearly * trend * price_effect * snap_effect
        sales = rng.poisson(np.clip(mean, 0.05, None)).astype(np.float64)
        if rng.random() < 0.3:  # some items are intermittent: scattered forced zeros
            sales[rng.random(n_days) < 0.25] = 0.0
        series.append(
            Series(
                item_id=f"{cat}_{i // len(stores) + 1}_{i + 1:03d}",
                dept_id=f"{cat}_1",
                cat_id=cat,
                store_id=store,
                state_id=store.split("_")[0],
                sales=sales,
                sell_price=price,
            )
        )
    return Dataset(calendar=cal, series=series)


def load_m5(directory: str | Path) -> Dataset:
    """Load the real Kaggle M5 CSVs (sales_train_*.csv, calendar.csv, sell_prices.csv)."""
    d = Path(directory)
    sales_path = next((p for p in d.glob("sales_train_*.csv")), None)
    if sales_path is None:
        raise FileNotFoundError(f"no sales_train_*.csv in {d}")

    with (d / "calendar.csv").open(newline="") as fh:
        cal_rows = list(csv.DictReader(fh))
    d_order = [r["d"] for r in cal_rows]  # d_1, d_2, ... in calendar order
    dow = np.array([(int(r["wday"]) + 5) % 7 for r in cal_rows], dtype=np.int64)  # M5 wday: 1=Sat
    month = np.array([int(r["month"]) for r in cal_rows], dtype=np.int64)
    week_of = {r["d"]: r["wm_yr_wk"] for r in cal_rows}

    with (d / "sell_prices.csv").open(newline="") as fh:
        price_map: dict[tuple[str, str, str], float] = {}
        for r in csv.DictReader(fh):
            price_map[(r["store_id"], r["item_id"], r["wm_yr_wk"])] = float(r["sell_price"])

    with sales_path.open(newline="") as fh:
        sales_rows = list(csv.DictReader(fh))
    sales_cols = [c for c in sales_rows[0] if c.startswith("d_")]
    snap_col = "snap_CA"
    snap = np.array([int(r.get(snap_col, 0)) for r in cal_rows[: len(sales_cols)]], dtype=np.int64)

    series: list[Series] = []
    for r in sales_rows:
        sales = np.array([float(r[c]) for c in sales_cols], dtype=np.float64)
        prices = np.array(
            [
                price_map.get((r["store_id"], r["item_id"], week_of.get(dc, "")), np.nan)
                for dc in d_order[: len(sales_cols)]
            ],
            dtype=np.float64,
        )
        series.append(
            Series(
                item_id=r["item_id"],
                dept_id=r["dept_id"],
                cat_id=r["cat_id"],
                store_id=r["store_id"],
                state_id=r["state_id"],
                sales=sales,
                sell_price=prices,
            )
        )
    n = len(sales_cols)
    cal = Calendar(dow=dow[:n], month=month[:n], snap=snap[:n])
    return Dataset(calendar=cal, series=series)


def sample_series(dataset: Dataset, n: int, seed: int = 0) -> Dataset:
    """A deterministic random subset of ``n`` series (same calendar). For tractable runs on the full
    real M5, whose ~30k-series design does not fit in memory on a laptop. ``n`` >= the series count
    returns the dataset unchanged."""
    if n >= len(dataset.series):
        return dataset
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(dataset.series), size=n, replace=False).tolist())
    return Dataset(calendar=dataset.calendar, series=[dataset.series[i] for i in idx])
