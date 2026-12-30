from __future__ import annotations
import numpy as np
import pandas as pd

def make_supervised(df: pd.DataFrame, threshold_c: float = 15.0) -> pd.DataFrame:
    """Build leak-free supervised rows.
    Target: y = 1 if NEXT day's min temp >= threshold_c.
    Features use only current/past information available at prediction time (end of day t).
    """
    out = df.copy().sort_values('date').reset_index(drop=True)
    out['y'] = (out['temp_min'].shift(-1) >= threshold_c).astype(int)
    # lags (past only)
    for lag in [1, 2, 3, 7, 14]:
        out[f'lag_{lag}'] = out['temp_min'].shift(lag)
    # rolling stats (past only, shifted to avoid including current? current day is known at prediction time; that's fine)
    out['roll_mean_7'] = out['temp_min'].rolling(7).mean()
    out['roll_std_7'] = out['temp_min'].rolling(7).std()
    out['roll_mean_30'] = out['temp_min'].rolling(30).mean()
    # calendar
    doy = out['date'].dt.dayofyear
    out['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
    out['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    # today's value is allowed (known at prediction time)
    out['temp_today'] = out['temp_min']

    feature_cols = ['temp_today','lag_1','lag_2','lag_3','lag_7','lag_14','roll_mean_7','roll_std_7','roll_mean_30','doy_sin','doy_cos']
    # drop rows with missing features or missing target (last row has no next day)
    out = out.dropna(subset=feature_cols + ['y']).reset_index(drop=True)
    out['y'] = out['y'].astype(int)
    return out[['date','y'] + feature_cols]

def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ('date','y')]
