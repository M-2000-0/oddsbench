# oddsbench spec (v1)

## Problem
Probabilistic forecast: will next day's minimum temperature be >= 15C? (Melbourne daily minimum temperatures, 1981-1990).

## Why this problem
- Real public time-series data.
- Clear time axis (daily).
- Binary event allows Brier score, log loss, and calibration.
- Easy to reason about leakage.

## Leakage rules
- Data is sorted by date; splits are expanding-window walk-forward (no shuffle).
- Train window ends strictly before test window starts.
- Features use only current/past information available at prediction time (lags, rolling stats, day-of-year, today's observed value).
- Target is next-day outcome (`shift(-1)`) and is never included as a feature.
- No test-fold tuning.

## Evaluation
- Walk-forward folds (min train 730 days, test 365 days, step 365 days).
- Metrics: Brier score, log loss, MAE (probability vs outcome).
- Calibration bins (predicted mean vs actual rate).
- Baseline: constant climatological positive rate.

## Models (v1)
- `baseline_constant_rate` (climatology)
- `logistic_regression`
- `gboost` (GradientBoostingClassifier)

## Output
- `reports/metrics.csv` (per fold/model)
- `reports/calibration.csv` (best model, aggregated bins)
- `reports/report.md` (summary + honesty checks)
