from __future__ import annotations
import numpy as np
import pandas as pd

def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))

def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def mae(y: np.ndarray, p: np.ndarray) -> float:
    # treat probability as point prediction for binary event
    return float(np.mean(np.abs(p - y)))

def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(p, bins) - 1
    rows = []
    for b in range(n_bins):
        mask = ids == b
        if not np.any(mask):
            continue
        rows.append({
            'bin_lo': bins[b],
            'bin_hi': bins[b+1],
            'count': int(mask.sum()),
            'pred_mean': float(p[mask].mean()),
            'actual_rate': float(y[mask].mean()),
        })
    return pd.DataFrame(rows)

def evaluate_fold(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        'brier': brier_score(y, p),
        'log_loss': log_loss(y, p),
        'mae': mae(y, p),
    }
