from __future__ import annotations
import pandas as pd
from pathlib import Path

def write_report(metrics: pd.DataFrame, calibration: pd.DataFrame, out_dir: str | Path, meta: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / 'metrics.csv'
    calib_path = out / 'calibration.csv'
    md_path = out / 'report.md'
    metrics.to_csv(metrics_path, index=False)
    calibration.to_csv(calib_path, index=False)

    # summary table: mean across folds
    summary = metrics.groupby('model')[['brier','log_loss','mae']].mean().reset_index().sort_values('brier')
    lines = []
    lines.append('# oddsbench report')
    lines.append('')
    lines.append('## Problem')
    lines.append(meta.get('problem',''))
    lines.append('')
    lines.append('## Data / split')
    lines.append(f"- dataset: {meta.get('dataset')}")
    lines.append(f"- rows (supervised): {meta.get('rows')}")
    lines.append(f"- folds: {meta.get('folds')}")
    lines.append(f"- threshold (next-day min temp >=): {meta.get('threshold_c')} C")
    lines.append(f"- target positive rate: {meta.get('positive_rate'):.3f}")
    lines.append('')
    lines.append('## Results (mean across walk-forward folds)')
    lines.append('')
    lines.append(summary.to_markdown(index=False))
    lines.append('')
    lines.append('## Calibration (selected model: best Brier)')
    lines.append('')
    if not calibration.empty:
        lines.append(calibration.to_markdown(index=False))
    else:
        lines.append('_no calibration bins_')
    lines.append('')
    lines.append('## Leakage / honesty checks')
    lines.append('- Time-ordered expanding-window walk-forward splits (no shuffle).')
    lines.append('- Features use only current/past day values (lags/rolling/day-of-year).')
    lines.append('- Target is next-day outcome (`shift(-1)`) and is never used as a feature.')
    lines.append('- Baseline included (constant climatological rate).')
    lines.append('')
    lines.append('## What would invalidate this')
    lines.append('- Dataset/source changes or missingness handling differences.')
    lines.append('- A feature accidentally using future information (leakage).')
    lines.append('- Regime shift (climate/distribution drift) outside the sample period.')
    lines.append('- Threshold choice tuned on test folds.')
    lines.append('')
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    return md_path
