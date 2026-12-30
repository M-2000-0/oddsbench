from __future__ import annotations
import pandas as pd
from pathlib import Path

def write_reliability_svg(calibration: pd.DataFrame, path: str | Path, title: str = "Reliability") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W,H,P = 420, 420, 50
    def sx(x): return P + x*(W-2*P)
    def sy(y): return H-P - y*(H-2*P)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    lines.append(f'<rect width="100%" height="100%" fill="white"/>')
    lines.append(f'<text x="{W/2}" y="24" text-anchor="middle" font-size="14" font-family="Arial">{title}</text>')
    # axes
    lines.append(f'<line x1="{P}" y1="{H-P}" x2="{W-P}" y2="{H-P}" stroke="black"/>')
    lines.append(f'<line x1="{P}" y1="{H-P}" x2="{P}" y2="{P}" stroke="black"/>')
    # perfect diagonal
    lines.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="#999" stroke-dasharray="4"/>')
    # ticks/labels
    for t in [0,0.5,1.0]:
        lines.append(f'<text x="{sx(t)}" y="{H-P+18}" text-anchor="middle" font-size="11">{t:.1f}</text>')
        lines.append(f'<text x="{P-8}" y="{sy(t)+4}" text-anchor="end" font-size="11">{t:.1f}</text>')
    lines.append(f'<text x="{W/2}" y="{H-6}" text-anchor="middle" font-size="12">Predicted probability</text>')
    lines.append(f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle" font-size="12">Observed rate</text>')
    # points
    if not calibration.empty:
        pts = []
        for _,r in calibration.iterrows():
            x,y = float(r['pred_mean']), float(r['actual_rate'])
            pts.append((x,y))
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="#1f77b4"/>')
            lines.append(f'<text x="{sx(x)+6:.1f}" y="{sy(y)-6:.1f}" font-size="9" font-family="Arial">{int(r["count"])}</text>')
        if len(pts) > 1:
            pts = sorted(pts)
            d = " ".join([f"{'M' if i==0 else 'L'} {sx(x):.1f} {sy(y):.1f}" for i,(x,y) in enumerate(pts)])
            lines.append(f'<path d="{d}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
    lines.append('</svg>')
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def write_report(metrics: pd.DataFrame, calibration: pd.DataFrame, summary: pd.DataFrame, out_dir: str | Path, meta: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / 'metrics.csv'
    calib_path = out / 'calibration.csv'
    summary_path = out / 'summary.csv'
    md_path = out / 'report.md'
    metrics.to_csv(metrics_path, index=False)
    calibration.to_csv(calib_path, index=False)
    summary.to_csv(summary_path, index=False)

    show = summary[['model','brier_mean','brier_std','log_loss_mean','mae_mean','ece_mean','brier_skill_vs_constant']].copy()
    for c in show.columns:
        if c != 'model': show[c] = show[c].map(lambda x: f"{x:.6f}")
    lines = []
    lines.append('# oddsbench report')
    lines.append('')
    lines.append('## Problem')
    lines.append(meta.get('problem',''))
    lines.append('')
    lines.append('## Data / split')
    lines.append(f"- dataset: {meta.get('dataset')}")
    lines.append(f"- rows (supervised): {meta.get('rows')}")
    lines.append(f"- folds: {meta.get('folds')} (expanding walk-forward, no shuffle)")
    lines.append(f"- threshold (next-day min temp >=): {meta.get('threshold_c')} C")
    lines.append(f"- target positive rate: {meta.get('positive_rate'):.3f}")
    lines.append('')
    lines.append('## Results (mean ± std across walk-forward folds)')
    lines.append('')
    lines.append(show.to_markdown(index=False))
    lines.append('')
    if 'best_brier_ci95' in meta:
        lo,hi = meta['best_brier_ci95']
        clo,chi = meta['const_brier_ci95']
        dlo,dhi = meta['brier_diff_ci95']
        lines.append('## Uncertainty (fold-level bootstrap, 95% CI)')
        lines.append('')
        lines.append(f"- best model ({meta.get('best_model')}) Brier: {lo:.4f} .. {hi:.4f}")
        lines.append(f"- constant baseline Brier: {clo:.4f} .. {chi:.4f}")
        lines.append(f"- improvement (constant - best): {dlo:.4f} .. {dhi:.4f}")
        lines.append('')
        lines.append('_Note: 7 folds only; bootstrap is over fold-level means (transparent but limited sample size)._')
        lines.append('')
    lines.append('## Calibration (best model by mean Brier)')
    lines.append('')
    if not calibration.empty:
        lines.append(calibration.to_markdown(index=False))
    else:
        lines.append('_no calibration bins_')
    lines.append('')
    lines.append('## Leakage / honesty checks')
    lines.append('- Time-ordered expanding-window walk-forward splits (no shuffle).')
    lines.append('- Train ends strictly before test starts (asserted).')
    lines.append('- Features use only current/past day information (lags/rolling/day-of-year).')
    lines.append('- Target is next-day outcome (`shift(-1)`) and is never used as a feature.')
    lines.append('- Baselines included (constant climatology + persistence).')
    lines.append('- No test-fold tuning; same feature set for all models.')
    lines.append('')
    lines.append('## What would invalidate this')
    lines.append('- Feature leakage (future info) or split contamination.')
    lines.append('- Distribution shift outside 1981–1990 Melbourne sample.')
    lines.append('- Threshold chosen/tuned on test folds.')
    lines.append('- Over-claiming: this is a process demo, not a production forecast.')
    lines.append('')
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    return md_path
