from __future__ import annotations
import pandas as pd
from dataclasses import dataclass

@dataclass
class Split:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame

def walk_forward_splits(df: pd.DataFrame, min_train: int = 730, test_size: int = 365, step: int = 365) -> list[Split]:
    """Expanding-window walk-forward splits. No shuffling. Time-ordered.
    train = [0 : train_end], test = [train_end : train_end+test_size]
    """
    df = df.sort_values('date').reset_index(drop=True)
    splits: list[Split] = []
    n = len(df)
    train_end = min_train
    k = 1
    while train_end + test_size <= n:
        train = df.iloc[:train_end].copy()
        test = df.iloc[train_end:train_end+test_size].copy()
        # leakage guard: train must end before test starts
        assert train['date'].max() < test['date'].min()
        splits.append(Split(name=f"fold_{k}", train=train, test=test))
        train_end += step
        k += 1
    if not splits:
        # fallback single split
        cut = int(n * 0.7)
        splits.append(Split(name="fold_1", train=df.iloc[:cut].copy(), test=df.iloc[cut:].copy()))
    return splits
