"""Logistic Regression (from scratch) dengan regularisasi L1, L2, dan Elastic Net.

Pemilik: C.
Pembanding: LogisticRegression(penalty="l1" / "l2" / "elasticnet", solver="saga").
"""
import numpy as np

from .base import BaseClassifier


class LogisticRegression(BaseClassifier):
    def __init__(self):
        # TODO(C): tentukan hyperparameter
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
