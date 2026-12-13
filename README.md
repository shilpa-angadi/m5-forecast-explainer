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
The Results section below reports **both** a real Kaggle M5 run (series samples) and the synthetic
default, each labelled; the synthetic generator keeps the whole pipeline reproducible with no download.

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

The full dataset is ~30k series over ~1,900 days. The design matrix is built in a Python loop, so the
full set does not fit in memory on a laptop — use `--sample N` to score a deterministic random subset
of `N` series (real sales, calendar and prices; just fewer series). The numbers below come from such a
run.

## Results

<!-- results:start -->
**Real Kaggle M5** (held-out last 28 days), scored on random series samples because the full ~30k-series
design does not fit in memory here (`--data data/m5 --sample N`):

| dataset | baseline MASE | model MASE | faithfulness | test points |
| --- | --- | --- | --- | --- |
| real M5, 1000-series sample | 1.202 | **0.987** | 0.923 | 28,000 |
| real M5, 300-series sample | 1.337 | 1.046 | 0.883 | 8,400 |
| synthetic default (no download) | 1.293 | **0.838** | 0.620 | 560 |

Reading this honestly: on **real** M5 the model's edge over the seasonal-naive baseline is **thin** — it
beats the baseline *forecast* on both samples (0.987 < 1.202; 1.046 < 1.337), but its absolute MASE sits
right around 1.0, and on the smaller sample it is slightly *above* 1.0 (worse than the naive one-step
reference MASE is scaled by). The **synthetic** data was easier than reality (model MASE 0.838). A
single-feature gradient-boosting model on lagged sales is a baseline, not a competitive M5 entry — that
is the honest takeaway. **Explanation faithfulness is higher on real data (0.88–0.92)** than synthetic
(0.62): the surrogate's headline driver (usually a sales lag) survives the model's own counterfactual
more often, and whenever it does not, the note withholds the claim. Full method and a worked example are
in [`evals/results.md`](evals/results.md).

The CI gate (`eval --check`, no `--data`) runs on the **synthetic** default so it is reproducible
without the ~450 MB download; it is not re-tuned to the real-data numbers.
<!-- results:end -->

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
