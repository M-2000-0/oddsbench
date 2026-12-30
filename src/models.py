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

def get_models():
    return [ConstantBaseline(), LogisticModel(), GBDTModel()]

def fit_predict(model, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> ModelResult:
    Xtr, ytr = train[feature_cols].values, train['y'].values
    Xte = test[feature_cols].values
    model.fit(Xtr, ytr)
    probs = np.clip(model.predict_proba(Xte), 0.001, 0.999)
    return ModelResult(name=model.name, probs=probs)
