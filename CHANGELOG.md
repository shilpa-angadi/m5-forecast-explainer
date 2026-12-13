# Changelog

2026-12-13 | features.py, explain.py | real M5 has NaN sell_price (products not on sale every week); the synthetic data never did, so the first real run crashed the explanation surrogate (lstsq "SVD did not converge"). Fix: keep sell_price NaN (HistGBM handles it natively), make price_ratio finite, standardise the surrogate with NaN-aware stats (missing -> at the mean). Regression test added (red-demoed).
2026-12-13 | data.py, cli.py | added sample_series + --sample N / --seed flags so the real ~30k-series M5 runs tractably on a subset. Real M5 numbers (sample 1000): baseline MASE 1.202, model MASE 0.987, faithfulness 0.923 over 28,000 test points. README/results updated with real + synthetic rows, both labelled. CI gate still runs on synthetic.

2026-12-12 | cli.py | wired a --data DIR flag into backtest / eval / explain so the real-M5 CSVs reach the pipeline via load_m5 (previously load_m5 existed but nothing invoked it from the CLI). Added 2 CLI tests (red-demoed); verified end-to-end on a 420-day M5-format CSV set (model MASE 0.828 < baseline 1.082). README now documents the Kaggle download + real-data run. Synthetic remains the default.

2026-12-12 | initial build | M5 demand forecaster with faithfulness-checked explanations. Runs on SYNTHETIC M5-schema data; a real-M5 loader (load_m5) is implemented but NOT run on the real Kaggle CSVs. Synthetic backtest: model MASE 0.838 vs seasonal-naive 1.293; explanation faithfulness 0.620 with unfaithful notes withheld. 15 tests, forecast + faithfulness gate. CI: lint / test / eval / attribution / secrets.

NOTE: the numbers above are SYNTHETIC (real schema, generated data). Replace with a real-M5 CSV run before citing them as real.
