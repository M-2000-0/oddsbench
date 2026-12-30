# oddsbench

A small **probabilistic forecasting & leak-free backtest lab** in Python.

`oddsbench` makes evaluation the product: time-ordered walk-forward splits, simple baselines, proper scoring rules, calibration, and a reproducible report. No leakage, no shuffled "time series" nonsense.

> The point is not a fancy model. The point is knowing whether you can trust the result.

## Problem (v1)

**Will Melbourne's next-day minimum temperature be >= 15°C?**

- Dataset: daily minimum temperatures (Melbourne, 1981–1990), public sample dataset.
- Target: next-day binary event (`temp_min.shift(-1) >= 15C`).
- Features: past/current-day lags, rolling stats, day-of-year sin/cos (leakage-safe).

## What it does

- **Leak-free walk-forward backtest** (expanding window, no shuffle, train-before-test asserted).
- **Baselines first:** constant climatology + persistence ("today implies tomorrow") baseline.
- **Models:** logistic regression, gradient boosting (sklearn).
- **Scoring:** Brier score, log loss, MAE, ECE (expected calibration error), Brier skill score.
- **Calibration:** binned reliability table + SVG reliability diagram.
- **Variance:** mean ± std across folds (not a single lucky split).
- **Report:** one command writes metrics/summary/calibration/report + reliability SVG.

## Quick start

```powershell
pip install -r requirements.txt
python run.py
python -m pytest -q
```

## Sample result (this dataset)

| model | Brier (mean ± std) | Log loss | ECE | Brier skill vs constant |
|---|---:|---:|---:|---:|
| logistic_regression | 0.0922 ± 0.0141 | 0.2857 | 0.0348 | +0.369 |
| gboost | 0.0986 ± 0.0152 | 0.3064 | 0.0454 | +0.325 |
| baseline_persistence_today | 0.1269 ± 0.0208 | 0.4212 | 0.0965 | +0.132 |
| baseline_constant_rate | 0.1462 ± 0.0252 | 0.4684 | 0.0346 | 0.000 |

Best model by mean Brier: **logistic regression** (beats constant + persistence baselines across 7 walk-forward folds). Reliability diagram: `reports/reliability.svg`.

> Honest note: this is a clean toy evaluation on a small public dataset. It demonstrates the process (leakage control, baselines, calibration), not a production forecast.

## Leakage / honesty rules

- Time-ordered expanding-window splits (no shuffle).
- Train ends strictly before test starts.
- Features use only current/past information.
- Target is next-day outcome and never used as a feature.
- Baseline included; no test-fold tuning.

See [`docs/spec.md`](docs/spec.md) and [`reports/report.md`](reports/report.md).

## Project layout

```text
oddsbench/
  run.py              # one-command evaluation + report
  requirements.txt
  data/
    daily-min-temperatures.csv
  src/
    ingest.py         # load/clean
    features.py       # leak-free supervised features
    split.py          # walk-forward splits
    models.py         # baselines + models
    eval.py           # Brier/log loss/MAE/calibration
    report.py         # markdown/csv report
  reports/
    report.md
    metrics.csv
    calibration.csv
  tests/
    test_pipeline.py
  docs/
    spec.md
```

## Roadmap

- [ ] Add a second dataset/task (finance/macro/housing) with same harness
- [ ] Reliability diagram plot (matplotlib optional)
- [ ] Rolling-origin backtest mode
- [ ] Confidence intervals / fold variance report
- [ ] Feature ablation + drift check

## License

MIT — see [`LICENSE`](LICENSE).
