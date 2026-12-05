# Freight Rate Prediction – Spotter ML Engineer Assessment

Predicts `posted_rate` for 12,000 validation loads and a fixed-lane December 2025 forecast.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# 1) train on data/train_test.csv, write validation_predictions.csv + December predictions
python run.py

# 2) (optional, ~3 min) also run the validation experiments -> results/backtest_metrics.csv
python run.py --backtest

# 3) validate outputs and create the December chart
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Outputs: `validation_predictions.csv` (`load_id,predicted_rate`), `data/december_chart_inputs.csv`
(filled `predicted_rate`), `scorer_results/candidate_december.png`.

## Repo layout

| Path | Purpose |
|---|---|
| `run.py` | End-to-end entry point |
| `src/pipeline.py` | Cleaning, features, model (`FreightModel`), metrics |
| `src/backtest.py` | Out-of-time + unseen-city validation |
| `score.py` | Provided scorer |
| `data/` | Provided inputs |
| `results/backtest_metrics.csv` | Validation results |

## Approach (short)

* **Data quality:** negative weights are sign flips (use `abs`); weight is clipped at 5,000 / 47,500 (flag);
  missing weight → median + flag; ~1.3 % of labels are extreme outliers (rate/mile >5 or <1) → trimmed from
  training (robust MAD rule) and an L1 loss is used; 8 validation cities never appear in training → geography
  is modelled with coordinates / distance, not city IDs.
* **Model:** `HistGradientBoostingRegressor` (L1 loss) on `log(rate)` using distance, haversine distance,
  detour ratio, equipment, weight features, coordinates and day-of-week, plus shrunk origin / destination /
  lane residual corrections (unseen cities get 0 correction).
* **Validation:** expanding-window time folds (test Aug, Sep, Oct; 7-day gap) because the real task is
  predicting future months, plus an unseen-city hold-out test. A random split would leak time and lanes.
* **Deliberately excluded:** `market_index` and `quote_signal`. They improved in-sample fit but made
  out-of-time predictions worse, and their distribution shifts in the validation period.
* Metrics: the scorer's final metric is hidden, so I report MAE, MAPE, median APE, and the same on rows with
  a plausible rate/mile (1–5). Median-type predictions (L1 loss) are robust to the corrupted labels.
