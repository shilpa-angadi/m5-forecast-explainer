# m5-forecast-explainer

Demand forecasting on M5-structured retail data, built the way the rest of this portfolio is: a
**baseline first**, then a model that has to beat it on a **held-out window**, and an explanation
layer whose claims are **checked against the model** so a forecast note never says more than the
numbers support.

## The shape of it

1. **Seasonal-naive baseline** — tomorrow looks like the same weekday last week. Simple, and
   genuinely hard to beat on intermittent retail demand. Every later number is quoted relative to it.
2. **Gradient boosting** — `HistGradientBoostingRegressor` on lag, rolling-mean, calendar, SNAP and
   price features. Scored against the baseline with **MASE** (mean absolute scaled error): below 1.0
   means it beat the seasonal-naive forecast on the test window.
3. **Explanations, checked** — for a given forecast the explainer names the features that moved it
   most and writes a plain-language note ("up ~18% on last week, mainly the rising 28-day trend"). A
   **faithfulness check** then ablates each named driver in the model and confirms the forecast
   actually moves the claimed way. A note that fails the check is not shown.

## On the data

The M5 dataset (Walmart daily sales, ~450 MB on Kaggle) is too large to vendor, so this repo ships a
**deterministic synthetic generator with M5's exact schema** — hierarchical items, a calendar with
SNAP flags, sell prices, weekly and yearly seasonality, promotions and intermittent zeros — so the
whole pipeline runs offline with no download. A **real-M5 CSV loader** (`load_m5`) reads the genuine
`sales_train_*.csv`, `calendar.csv` and `sell_prices.csv` when you point it at them. Numbers below
are measured on the **synthetic** data and labelled as such; the real-data run is the release step.

## Run it

No data download, no keys.

```bash
uv sync
uv run m5explain backtest          # baseline vs model MASE on the held-out window
uv run m5explain explain --item FOODS_1_001 --store CA_1   # a checked forecast note
uv run m5explain eval --check      # CI gate: model beats baseline + explanations are faithful
```

## Results

<!-- results:start -->
Held-out backtest on the **synthetic** dataset (20 series, last 28 days held out, 560 forecasts):

| forecaster | MASE (test) | MAE (test) |
| --- | --- | --- |
| seasonal-naive (lag-7) | 1.293 | 15.26 |
| gradient boosting | **0.838** | **9.89** |

MASE < 1.0 means beating seasonal-naive; the model cuts MAE 35% over the baseline. **Explanation
faithfulness: 0.620** — the cheap surrogate's headline driver survives the model's own counterfactual
62% of the time, and the other 38% are *withheld* (the note says "no driver passed the check") so a
user never sees an unsupported claim. Numbers are SYNTHETIC; full write-up, a worked example, and the
cross-check method are in [`evals/results.md`](evals/results.md).
<!-- results:end -->

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
