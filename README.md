# oddsbench

Walk-forward probabilistic backtest/evaluation harness for a small binary forecasting task (Python).

## Scope / invariant
- **Scope:** load a time-ordered CSV dataset, build leak-safe supervised features, run expanding walk-forward folds, score baseline/model probabilities, and write a reproducible report.
- **Core invariant (code/tests):** evaluation is time-ordered and leak-checked — train ends before test starts and target/future fields are excluded from features (`tests/test_pipeline.py`, `src/split.py`, `src/features.py`).

## Assumes / Guarantees / Non-Goals

| Category | Statement | Grounding |
|---|---|---|
| Assumes | Input CSV has `Date` and `Temp` columns (daily min temperatures). | `src/ingest.py` |
| Assumes | Dependencies in `requirements.txt` are installed (pandas, numpy, scikit-learn, tabulate, pytest). | `requirements.txt`, imports |
| Assumes | `python run.py` is executed from the repo (or with repo-relative paths available as coded). | `run.py` (`ROOT = Path(__file__).resolve().parent`) |
| Guarantees | Walk-forward splits are time-ordered and `train.date.max() < test.date.min()` (asserted). | `src/split.py`, `test_no_leakage_in_splits` |
| Guarantees | Supervised features exclude `y`, `date`, `temp_min` (target/raw next-day source column not used as feature). | `src/features.py`, `test_target_not_in_features` |
| Guarantees | Metric functions return values in expected ranges for valid probabilities (Brier/ECE in [0,1], log loss > 0 in test case). | `src/eval.py`, `test_metrics_range` |
| Guarantees | Brier Skill Score behaves as expected in the unit test. | `src/eval.py`, `test_brier_skill_score` |
| Guarantees | Report artifacts are generated (metrics/calibration/summary/report/reliability SVG) by `run.py`. | `src/report.py`, `run.py` |
| Non-Goal | Not a production forecasting system or trading signal. | README/report wording; no deployment/serving code |
| Non-Goal | No guarantee that model rankings generalize beyond the included dataset/folds. | Walk-forward report is dataset-specific |
| Non-Goal | No hyperparameter tuning framework or test-fold tuning. | `run.py` uses fixed model configs |
| Non-Goal | No external data fetch in `run.py` (dataset is local CSV). | `run.py`, `data/` |

## Verification (exact commands)

```powershell
pip install -r requirements.txt
python -m pytest -q
python run.py
```

CI (GitHub Actions, `.github/workflows/ci.yml`): runs on `push`/`pull_request` on `ubuntu-latest` with Python 3.12 and executes:
```sh
pip install -r requirements.txt
python -m pytest -q
python run.py
```

## CLI / entrypoint
- No CLI flags. Entrypoint: `python run.py`.
- Fixed config in `run.py`: `DATA=data/daily-min-temperatures.csv`, `THRESHOLD_C=15.0`, walk-forward `min_train=730, test_size=365, step=365`.

## Outputs (generated)
- `reports/metrics.csv` (per-fold, per-model)
- `reports/summary.csv` (mean/std + Brier skill vs constant baseline)
- `reports/calibration.csv` (best-model calibration bins)
- `reports/reliability.svg` (best-model reliability diagram)
- `reports/report.md` (human-readable report)

The `reports/` files currently in the repo are sample artifacts produced by running `python run.py` on the included dataset; regenerate locally to reproduce.

## Sample output (from included `reports/summary.csv`)

| model | brier_mean | brier_std | brier_skill_vs_constant |
|---|---:|---:|---:|
| logistic_no_calendar (ablation) | 0.091870 | 0.013601 | 0.371576 |
| logistic_regression | 0.092238 | 0.014143 | 0.369064 |
| gboost | 0.098649 | 0.015213 | 0.325211 |
| baseline_persistence_today | 0.126884 | 0.020799 | 0.132074 |
| baseline_constant_rate | 0.146192 | 0.025194 | 0.000000 |

*These numbers are from the included generated report artifacts for the fixed dataset/config; they are not universal claims.*

## Known failure modes / limits
- **Dataset-specific:** included sample is Melbourne daily minimum temperatures (1981–1990). Results do not generalize automatically.
- **Small/old dataset:** regime shift and limited sample period apply.
- **Threshold is fixed in code (`15.0C`)**; changing it changes the task/class balance.
- **Persistence baseline uses a fixed heuristic smoothing** (`0.85/0.15` when today is above/below threshold) in `src/models.py`.
- **No missing-data strategy beyond basic ingest cleaning** (`dropna` on date/temp after parsing).
- **No confidence intervals/bootstrap**; summary reports fold mean/std only.
- **`run.py` assumes repo layout/working paths** as coded (`Path(__file__).resolve().parent`).

## Maintenance status
- **Status:** active prototype / research artifact (v1).
- **Evidence:** tests + CI workflow + generated sample report artifacts in repo.
- **No stability/SLA guarantee.**

## License
MIT (`LICENSE`, Copyright (c) 2026 Patricio Zambrano).
