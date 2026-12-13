# Results

Held-out backtest on the **synthetic** M5-structured dataset (`generate_synthetic`, seed 0): 20
series, 420 days, the last **28 days** held out and never trained on. Reproduce with
`m5explain backtest`. Numbers are on synthetic data and labelled **SYNTHETIC**; the real-M5 run (via
`load_m5`) is the release step.

## Accuracy vs the baseline — SYNTHETIC

| forecaster | MASE (test) | MAE (test) |
| --- | --- | --- |
| seasonal-naive (lag-7) | 1.293 | 15.26 |
| gradient boosting | **0.838** | **9.89** |

MASE scales test error by the seasonal-naive method's average one-step error on the training window,
so **< 1.0 means beating seasonal-naive**. The model lands at 0.838 — a 35% cut in mean absolute
error over the baseline on 560 held-out forecasts. It wins because the generator bakes in signal the
weekly lag cannot see: a price response, SNAP-day lifts and a slow trend, all of which the model gets
as features.

The baseline's own test MASE is 1.29 (> 1) because the held-out window is simply harder to predict
than the in-sample stretch that sets the MASE scale — expected, and exactly why the scaled comparison
on the *same* window is the honest read.

## Explanation faithfulness — SYNTHETIC

Explanations come from a cheap global-linear surrogate of the model; each named driver is then
verified against the model's own counterfactual (set the feature back to typical, re-predict, check
the forecast moves the claimed way).

- **Faithfulness rate: 0.620** — on a 300-forecast sample, the surrogate's headline driver survives
  the model's counterfactual check 62% of the time.
- The other 38% are **not shown as claims**: the note degrades to *"No driver passed the faithfulness
  check, so none is claimed."* An end user therefore never sees a driver the model does not back up.

A faithful note (item `HOUSEHOLD_1_002`, store `CA_1`):

```
Forecast 28.6 units, down ~8% on last week (31). The biggest factor is the day of week, lifting it above a typical day.
  [faithful] dow              surrogate= +6.28  model_effect= +9.73
  [withheld] roll_mean_28     surrogate= -3.94  model_effect= -2.26
  [withheld] snap             surrogate= -1.93  model_effect= +0.00
```

The headline (`dow`) is kept because the surrogate's sign (+) matches the model's counterfactual (+).
`snap` is dropped: the surrogate says it lowers the forecast, but the model's counterfactual for this
row is exactly 0 — the model does not use SNAP here, so the claim is withheld.

## Gate

`m5explain eval --check` fails the build unless the model beats the baseline, its MASE stays under
1.0, and faithfulness stays at or above 0.55. Floors sit below the measured numbers to catch
regressions, not to be met exactly.

## The limit, stated plainly

62% surrogate faithfulness is a real ceiling of a *linear* explanation of a *non-linear* model: the
cheap surrogate is often locally wrong, and the system's honesty comes from catching that and staying
quiet rather than from the surrogate being good. A per-forecast method that reads the model more
closely (a local surrogate fitted per row, or tree SHAP) would raise the faithful rate; it is the
documented next step. The point this repo makes is that the faithfulness number is **measured and
enforced**, so a note never over-claims.

## Real Kaggle M5 run (2026-12-13)

Scored on deterministic random series samples (the full ~30,490-series design does not fit in memory on
a laptop; `--data data/m5 --sample N`). Real sales, calendar and sell-prices.

| dataset | baseline MASE | model MASE | faithfulness | test points |
| --- | --- | --- | --- | --- |
| real M5, 1000-series sample (seed 0) | 1.202 | 0.987 | 0.923 | 28,000 |
| real M5, 300-series sample (seed 0) | 1.337 | 1.046 | 0.883 | 8,400 |
| synthetic default | 1.293 | 0.838 | 0.620 | 560 |

Honest reading: on real M5 the model beats the seasonal-naive *forecast* on both samples but its absolute
MASE is ~1.0 (slightly above on the 300-sample) — a single-feature gradient-boosting model on lagged
sales is a baseline, not a competitive M5 entry. Synthetic was easier (0.838). Faithfulness is higher on
real data (0.88-0.92) than synthetic (0.62). The samples are subsets, so treat them as indicative (Rule:
quantify uncertainty) rather than a full-dataset score.

Running the real data also surfaced a real bug: M5 leaves sell_price NaN for weeks a product was not on
sale, which the synthetic generator never produced. The first real run crashed in the explanation
surrogate (lstsq "SVD did not converge"). Fixed: sell_price stays NaN (the gradient-boosting model splits
on it natively), price_ratio is kept finite, and the surrogate standardises with NaN-aware statistics
(missing -> at the mean). Regression test added.
