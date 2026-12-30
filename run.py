from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.ingest import load_daily_min_temps
from src.features import make_supervised, feature_columns
from src.split import walk_forward_splits
from src.models import get_models, fit_predict
from src.eval import evaluate_fold, calibration_bins
from src.report import write_report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'daily-min-temperatures.csv'
REPORTS = ROOT / 'reports'

THRESHOLD_C = 15.0


def main():
    df = load_daily_min_temps(DATA)
    sup = make_supervised(df, threshold_c=THRESHOLD_C)
    feat_cols = feature_columns(sup)
    splits = walk_forward_splits(sup, min_train=730, test_size=365, step=365)

    rows = []
    all_calib = []
    for sp in splits:
        y = sp.test['y'].values
        for model in get_models():
            res = fit_predict(model, sp.train, sp.test, feat_cols)
            m = evaluate_fold(y, res.probs)
            rows.append({'fold': sp.name, 'model': res.name, **m, 'n_test': len(y), 'base_rate_test': float(y.mean())})
            # collect calibration for best-model candidate later; keep all
            cal = calibration_bins(y, res.probs, n_bins=10)
            cal['fold'] = sp.name
            cal['model'] = res.name
            all_calib.append(cal)

    metrics = pd.DataFrame(rows)
    calib_all = pd.concat(all_calib, ignore_index=True) if all_calib else pd.DataFrame()

    # choose best model by mean brier for calibration display
    best = metrics.groupby('model')['brier'].mean().sort_values().index[0]
    calib_best = calib_all[calib_all['model'] == best].copy() if not calib_all.empty else pd.DataFrame()
    # aggregate calibration across folds by bin
    if not calib_best.empty:
        calib_best = (calib_best.groupby(['bin_lo','bin_hi'], as_index=False)
                      .agg(count=('count','sum'), pred_mean=('pred_mean','mean'), actual_rate=('actual_rate','mean')))

    meta = {
        'problem': f'Probabilistic forecast: will next day\'s minimum temperature be >= {THRESHOLD_C}C? (Melbourne daily min temps)',
        'dataset': 'daily-min-temperatures.csv (Melbourne, 1981-1990; public sample dataset)',
        'rows': len(sup),
        'folds': len(splits),
        'threshold_c': THRESHOLD_C,
        'positive_rate': float(sup['y'].mean()),
    }

    report_path = write_report(metrics, calib_best, REPORTS, meta)

    # console summary
    summary = metrics.groupby('model')[['brier','log_loss','mae']].mean().sort_values('brier')
    print('oddsbench — walk-forward probabilistic forecast evaluation')
    print(f"dataset rows: {len(sup)}  folds: {len(splits)}  threshold: {THRESHOLD_C}C  positive_rate: {meta['positive_rate']:.3f}")
    print()
    print(summary.to_string())
    print()
    print(f"best model (mean Brier): {best}")
    print(f"report: {report_path}")

if __name__ == '__main__':
    main()
