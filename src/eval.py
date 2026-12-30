from __future__ import annotations
import numpy as np
import pandas as pd

def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))

def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(p - y)))

def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(p, bins) - 1
    total = len(y)
    err = 0.0
    for b in range(n_bins):
        mask = ids == b
        if not np.any(mask):
            continue
        err += (mask.sum() / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(err)

def brier_skill_score(brier_model: float, brier_baseline: float) -> float:
    if brier_baseline == 0:
        return 0.0
    return float(1.0 - (brier_model / brier_baseline))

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
            'gap': float(abs(float(p[mask].mean()) - float(y[mask].mean()))),
        })
    return pd.DataFrame(rows)

def evaluate_fold(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        'brier': brier_score(y, p),
        'log_loss': log_loss(y, p),
        'mae': mae(y, p),
        'ece': ece(y, p),
    }

def bootstrap_mean_ci(values, n: int = 2000, seed: int = 42, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    vals = np.array(list(values), dtype=float)
    if len(vals) == 0:
        return (0.0, 0.0)
    means = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n)]
    lo, hi = np.quantile(means, [alpha/2, 1-alpha/2])
    return float(lo), float(hi)

