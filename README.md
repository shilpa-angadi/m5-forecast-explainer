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
`sales_train_*.csv`, `calendar.csv` and `sell_prices.csv` when you point it at them with `--data`.
Numbers below are measured on the **synthetic** data and labelled as such; the real-data run is the
release step.

## Run it

No data download, no keys.

```bash
uv sync
uv run m5explain backtest          # baseline vs model MASE on the held-out window
uv run m5explain explain --item FOODS_1_001 --store CA_1   # a checked forecast note
uv run m5explain eval --check      # CI gate: model beats baseline + explanations are faithful
```

### Running on the real Kaggle M5 data

The loader and the `--data` flag are tested, but the headline numbers above are still synthetic. To
produce real-M5 numbers:

1. On [kaggle.com/competitions/m5-forecasting-accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy),
   accept the competition rules (one click, free Kaggle account).
2. Download the data — either from the website's **Data** tab, or with the Kaggle CLI once your API
   token is in `~/.kaggle/kaggle.json`:
   ```bash
   kaggle competitions download -c m5-forecasting-accuracy -p data/m5
   unzip -o data/m5/m5-forecasting-accuracy.zip -d data/m5
   ```
   You should end up with `data/m5/calendar.csv`, `data/m5/sell_prices.csv` and
   `data/m5/sales_train_validation.csv` (plus `sales_train_evaluation.csv`).
3. Point the pipeline at that directory:
   ```bash
   uv run m5explain backtest --data data/m5
   uv run m5explain eval --check --data data/m5
   uv run m5explain explain --item FOODS_1_001 --store CA_1 --data data/m5
   ```

That full dataset is ~30k series over ~1,900 days, so the backtest takes longer and uses more memory
than the 20-series synthetic default. Paste the resulting MASE/faithfulness row to replace the
synthetic numbers here (keep the synthetic row too, labelled, for reproducibility without the download).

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
