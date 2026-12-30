import pandas as pd
from src.ingest import load_daily_min_temps
from src.features import make_supervised, feature_columns
from src.split import walk_forward_splits
from src.eval import brier_score, log_loss


def test_no_leakage_in_splits():
    df = load_daily_min_temps('data/daily-min-temperatures.csv')
    sup = make_supervised(df, threshold_c=15.0)
    splits = walk_forward_splits(sup)
    assert len(splits) >= 1
    for sp in splits:
        assert sp.train['date'].max() < sp.test['date'].min()
        assert sp.train.index.is_monotonic_increasing
        assert sp.test.index.is_monotonic_increasing


def test_target_not_in_features():
    df = load_daily_min_temps('data/daily-min-temperatures.csv')
    sup = make_supervised(df, threshold_c=15.0)
    feats = feature_columns(sup)
    assert 'y' not in feats
    assert 'date' not in feats
    assert 'temp_min' not in feats  # raw same-day is named temp_today; raw col not present


def test_metrics_range():
    y = pd.Series([0,1,0,1]).values
    p = pd.Series([0.1,0.9,0.2,0.8]).values
    assert 0 <= brier_score(y,p) <= 1
    assert log_loss(y,p) > 0
