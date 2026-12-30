from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

@dataclass
class ModelResult:
    name: str
    probs: np.ndarray

class ConstantBaseline:
    name = "baseline_constant_rate"
    def fit(self, X, y):
        self.rate_ = float(np.mean(y))
        return self
    def predict_proba(self, X):
        return np.full(len(X), self.rate_)

class PersistenceBaseline:
    """Naive: tomorrow will be like today (based on temp_today >= threshold indicator passed as col 0 context).
    Here we use the actual today temp feature: p = 1 if today's temp >= 15 else 0, smoothed."""
    name = "baseline_persistence_today"
    def __init__(self, threshold_c: float = 15.0):
        self.threshold_c = threshold_c
    def fit(self, X, y):
        return self
    def predict_proba(self, X):
        # X[:,0] is temp_today
        today = X[:, 0]
        p = np.where(today >= self.threshold_c, 0.85, 0.15)
        return p.astype(float)

class LogisticModel:
    name = "logistic_regression"
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, solver='lbfgs')
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

class GBDTModel:
    name = "gboost"
    def __init__(self):
        self.model = GradientBoostingClassifier(random_state=42)
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

class LogisticNoCalendar:
    """Ablation: logistic regression without day-of-year sin/cos features."""
    name = "logistic_no_calendar"
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, solver='lbfgs')
    def fit(self, X, y):
        # drop last 2 columns (doy_sin, doy_cos) by convention
        self.model.fit(X[:, :-2], y)
        return self
    def predict_proba(self, X):
        return self.model.predict_proba(X[:, :-2])[:, 1]

def get_models(threshold_c: float = 15.0):
    return [ConstantBaseline(), PersistenceBaseline(threshold_c=threshold_c), LogisticModel(), GBDTModel(), LogisticNoCalendar()]

def fit_predict(model, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> ModelResult:
    Xtr, ytr = train[feature_cols].values, train['y'].values
    Xte = test[feature_cols].values
    model.fit(Xtr, ytr)
    probs = np.clip(model.predict_proba(Xte), 0.001, 0.999)
    return ModelResult(name=model.name, probs=probs)
