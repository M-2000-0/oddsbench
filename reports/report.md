# oddsbench report

## Problem
Probabilistic forecast: will next day's minimum temperature be >= 15.0C? (Melbourne daily min temps)

## Data / split
- dataset: daily-min-temperatures.csv (Melbourne, 1981-1990; public sample dataset)
- rows (supervised): 3621
- folds: 7
- threshold (next-day min temp >=): 15.0 C
- target positive rate: 0.180

## Results (mean across walk-forward folds)

| model                  |     brier |   log_loss |      mae |
|:-----------------------|----------:|-----------:|---------:|
| logistic_regression    | 0.0922376 |   0.285702 | 0.181573 |
| gboost                 | 0.0986486 |   0.306431 | 0.183657 |
| baseline_constant_rate | 0.146192  |   0.468385 | 0.292001 |

## Calibration (selected model: best Brier)

|   bin_lo |   bin_hi |   count |   pred_mean |   actual_rate |
|---------:|---------:|--------:|------------:|--------------:|
|      0   |      0.1 |    1505 |    0.021184 |      0.017819 |
|      0.1 |      0.2 |     255 |    0.147753 |      0.145361 |
|      0.2 |      0.3 |     183 |    0.249291 |      0.300657 |
|      0.3 |      0.4 |     139 |    0.34926  |      0.375592 |
|      0.4 |      0.5 |     139 |    0.450576 |      0.518795 |
|      0.5 |      0.6 |     109 |    0.549632 |      0.499348 |
|      0.6 |      0.7 |      89 |    0.641565 |      0.580357 |
|      0.7 |      0.8 |      55 |    0.740816 |      0.57619  |
|      0.8 |      0.9 |      50 |    0.842061 |      0.753571 |
|      0.9 |      1   |      31 |    0.93871  |      0.633333 |

## Leakage / honesty checks
- Time-ordered expanding-window walk-forward splits (no shuffle).
- Features use only current/past day values (lags/rolling/day-of-year).
- Target is next-day outcome (`shift(-1)`) and is never used as a feature.
- Baseline included (constant climatological rate).

## What would invalidate this
- Dataset/source changes or missingness handling differences.
- A feature accidentally using future information (leakage).
- Regime shift (climate/distribution drift) outside the sample period.
- Threshold choice tuned on test folds.
