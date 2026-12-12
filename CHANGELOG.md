# Changelog

2026-12-12 | cli.py | wired a --data DIR flag into backtest / eval / explain so the real-M5 CSVs reach the pipeline via load_m5 (previously load_m5 existed but nothing invoked it from the CLI). Added 2 CLI tests (red-demoed); verified end-to-end on a 420-day M5-format CSV set (model MASE 0.828 < baseline 1.082). README now documents the Kaggle download + real-data run. Synthetic remains the default.

2026-12-12 | initial build | M5 demand forecaster with faithfulness-checked explanations. Runs on SYNTHETIC M5-schema data; a real-M5 loader (load_m5) is implemented but NOT run on the real Kaggle CSVs. Synthetic backtest: model MASE 0.838 vs seasonal-naive 1.293; explanation faithfulness 0.620 with unfaithful notes withheld. 15 tests, forecast + faithfulness gate. CI: lint / test / eval / attribution / secrets.

NOTE: the numbers above are SYNTHETIC (real schema, generated data). Replace with a real-M5 CSV run before citing them as real.
