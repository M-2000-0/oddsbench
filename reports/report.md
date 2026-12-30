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
| logistic_regression        |     0.092238 |    0.014143 |        0.285702 |   0.181573 |   0.034751 |                  0.369064 |
| gboost                     |     0.098649 |    0.015213 |        0.306431 |   0.183657 |   0.045391 |                  0.325211 |
| baseline_persistence_today |     0.126884 |    0.020799 |        0.421182 |   0.254384 |   0.096536 |                  0.132074 |
| baseline_constant_rate     |     0.146192 |    0.025194 |        0.468385 |   0.292001 |   0.03457  |                  0        |

## Calibration (best model by mean Brier)

|   bin_lo |   bin_hi |   count |   pred_mean |   actual_rate |       gap |
|---------:|---------:|--------:|------------:|--------------:|----------:|
|      0   |      0.1 |    1505 |    0.021184 |      0.017819 | 0.0075673 |
|      0.1 |      0.2 |     255 |    0.147753 |      0.145361 | 0.0435799 |
|      0.2 |      0.3 |     183 |    0.249291 |      0.300657 | 0.0664627 |
|      0.3 |      0.4 |     139 |    0.34926  |      0.375592 | 0.0559208 |
|      0.4 |      0.5 |     139 |    0.450576 |      0.518795 | 0.0715073 |
|      0.5 |      0.6 |     109 |    0.549632 |      0.499348 | 0.0939002 |
|      0.6 |      0.7 |      89 |    0.641565 |      0.580357 | 0.0774316 |
|      0.7 |      0.8 |      55 |    0.740816 |      0.57619  | 0.263303  |
|      0.8 |      0.9 |      50 |    0.842061 |      0.753571 | 0.11215   |
|      0.9 |      1   |      31 |    0.93871  |      0.633333 | 0.358586  |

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
