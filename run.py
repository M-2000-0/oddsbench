from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from src.ingest import load_daily_min_temps
from src.features import make_supervised, feature_columns
from src.split import walk_forward_splits
from src.models import get_models, fit_predict
from src.eval import evaluate_fold, calibration_bins, brier_skill_score, bootstrap_mean_ci
from src.report import write_report, write_reliability_svg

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
        for model in get_models(threshold_c=THRESHOLD_C):
            res = fit_predict(model, sp.train, sp.test, feat_cols)
            m = evaluate_fold(y, res.probs)
            rows.append({'fold': sp.name, 'model': res.name, **m, 'n_test': len(y), 'base_rate_test': float(y.mean())})
            cal = calibration_bins(y, res.probs, n_bins=10)
            cal['fold'] = sp.name
            cal['model'] = res.name
            all_calib.append(cal)

    metrics = pd.DataFrame(rows)
    calib_all = pd.concat(all_calib, ignore_index=True) if all_calib else pd.DataFrame()

    summary = metrics.groupby('model')[['brier','log_loss','mae','ece']].agg(['mean','std']).reset_index()
    # flatten columns
    summary.columns = ['model'] + [f"{a}_{b}" for a,b in summary.columns[1:]]
    baseline_brier = float(metrics[metrics['model']=='baseline_constant_rate']['brier'].mean())
    bss = metrics.groupby('model')['brier'].mean().apply(lambda x: brier_skill_score(x, baseline_brier)).reset_index()
    bss.columns = ['model','brier_skill_vs_constant']
    summary = summary.merge(bss, on='model').sort_values('brier_mean')

    best = summary.iloc[0]['model']
    # bootstrap CI over fold-level Brier means (small-n fold bootstrap; transparent)
    best_scores = metrics[metrics['model']==best]['brier'].values
    const_scores = metrics[metrics['model']=='baseline_constant_rate']['brier'].values
    best_ci = bootstrap_mean_ci(best_scores)
    const_ci = bootstrap_mean_ci(const_scores)
    diff = const_scores - best_scores  # positive = best better
    diff_ci = bootstrap_mean_ci(diff)
    meta_extra = {'best_brier_ci95': best_ci, 'const_brier_ci95': const_ci, 'brier_diff_ci95': diff_ci}

    calib_best = calib_all[calib_all['model'] == best].copy() if not calib_all.empty else pd.DataFrame()
    if not calib_best.empty:
        calib_best = (calib_best.groupby(['bin_lo','bin_hi'], as_index=False)
                      .agg(count=('count','sum'), pred_mean=('pred_mean','mean'), actual_rate=('actual_rate','mean'), gap=('gap','mean')))

    meta = {
        'problem': f"Probabilistic forecast: will next day's minimum temperature be >= {THRESHOLD_C}C? (Melbourne daily min temps)",
        'dataset': 'daily-min-temperatures.csv (Melbourne, 1981-1990; public sample dataset)',
        'rows': len(sup),
        'folds': len(splits),
        'threshold_c': THRESHOLD_C,
        'positive_rate': float(sup['y'].mean()),
        'best_model': best,
        **meta_extra,
    }

    report_path = write_report(metrics, calib_best, summary, REPORTS, meta)
    svg_path = write_reliability_svg(calib_best, REPORTS / 'reliability.svg', title=f"Reliability: {best}")

    print('oddsbench — walk-forward probabilistic forecast evaluation')
    print(f"dataset rows: {len(sup)}  folds: {len(splits)}  threshold: {THRESHOLD_C}C  positive_rate: {meta['positive_rate']:.3f}")
    print()
    print(summary[['model','brier_mean','brier_std','log_loss_mean','ece_mean','brier_skill_vs_constant']].to_string(index=False))
    print()
    print(f"best model (mean Brier): {best}")
    print(f"best Brier 95% bootstrap CI (fold-level): {best_ci[0]:.4f}..{best_ci[1]:.4f}")
    print(f"constant baseline Brier 95% CI: {const_ci[0]:.4f}..{const_ci[1]:.4f}")
    print(f"Brier improvement (constant-best) 95% CI: {diff_ci[0]:.4f}..{diff_ci[1]:.4f}")
    print(f"report: {report_path}")
    print(f"reliability svg: {svg_path}")

if __name__ == '__main__':
    main()
