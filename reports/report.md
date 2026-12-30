# oddsbench report

## Problem
Probabilistic forecast: will next day's minimum temperature be >= 15.0C? (Melbourne daily min temps)

## Data / split
- dataset: daily-min-temperatures.csv (Melbourne, 1981-1990; public sample dataset)
- rows (supervised): 3621
- folds: 7 (expanding walk-forward, no shuffle)
- threshold (next-day min temp >=): 15.0 C
- target positive rate: 0.180

## Results (mean ± std across walk-forward folds)

| model                      |   brier_mean |   brier_std |   log_loss_mean |   mae_mean |   ece_mean |   brier_skill_vs_constant |
|:---------------------------|-------------:|------------:|----------------:|-----------:|-----------:|--------------------------:|
| logistic_no_calendar       |     0.09187  |    0.013601 |        0.287192 |   0.181687 |   0.039571 |                  0.371576 |
| logistic_regression        |     0.092238 |    0.014143 |        0.285702 |   0.181573 |   0.034751 |                  0.369064 |
| gboost                     |     0.098649 |    0.015213 |        0.306431 |   0.183657 |   0.045391 |                  0.325211 |
| baseline_persistence_today |     0.126884 |    0.020799 |        0.421182 |   0.254384 |   0.096536 |                  0.132074 |
| baseline_constant_rate     |     0.146192 |    0.025194 |        0.468385 |   0.292001 |   0.03457  |                  0        |

## Uncertainty (fold-level bootstrap, 95% CI)

- best model (logistic_no_calendar) Brier: 0.0841 .. 0.1023
- constant baseline Brier: 0.1269 .. 0.1631
- improvement (constant - best): 0.0388 .. 0.0685

_Note: 7 folds only; bootstrap is over fold-level means (transparent but limited sample size)._

## Calibration (best model by mean Brier)

|   bin_lo |   bin_hi |   count |   pred_mean |   actual_rate |        gap |
|---------:|---------:|--------:|------------:|--------------:|-----------:|
|      0   |      0.1 |    1490 |    0.024712 |     0.0178771 | 0.00909066 |
|      0.1 |      0.2 |     300 |    0.147251 |     0.155629  | 0.0286783  |
|      0.2 |      0.3 |     176 |    0.24914  |     0.306339  | 0.0725332  |
|      0.3 |      0.4 |     149 |    0.353554 |     0.434859  | 0.113067   |
|      0.4 |      0.5 |     116 |    0.446031 |     0.383449  | 0.120661   |
|      0.5 |      0.6 |      89 |    0.545794 |     0.593128  | 0.0936967  |
|      0.6 |      0.7 |      89 |    0.64915  |     0.580368  | 0.070131   |
|      0.7 |      0.8 |      62 |    0.746339 |     0.682784  | 0.182122   |
|      0.8 |      0.9 |      51 |    0.849152 |     0.718254  | 0.145267   |
|      0.9 |      1   |      33 |    0.941165 |     0.683333  | 0.315111   |

## Leakage / honesty checks
- Time-ordered expanding-window walk-forward splits (no shuffle).
- Train ends strictly before test starts (asserted).
- Features use only current/past day information (lags/rolling/day-of-year).
- Target is next-day outcome (`shift(-1)`) and is never used as a feature.
- Baselines included (constant climatology + persistence).
- No test-fold tuning; same feature set for all models.

## What would invalidate this
- Feature leakage (future info) or split contamination.
- Distribution shift outside 1981–1990 Melbourne sample.
- Threshold chosen/tuned on test folds.
- Over-claiming: this is a process demo, not a production forecast.
