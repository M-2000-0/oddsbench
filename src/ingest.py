from __future__ import annotations
import pandas as pd
from pathlib import Path

def load_daily_min_temps(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # expected columns: Date, Temp
    df.columns = [c.strip().lower() for c in df.columns]
    df['date'] = pd.to_datetime(df['date'])
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce')
    df = df.dropna(subset=['date', 'temp']).sort_values('date').reset_index(drop=True)
    df = df.rename(columns={'temp': 'temp_min'})
    return df[['date', 'temp_min']]
