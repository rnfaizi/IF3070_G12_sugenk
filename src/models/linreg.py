"""Linear Regression (from scratch) dengan gradient descent dan regularisasi L1/L2.

Pemilik: E.
Pembanding: LinearRegression, Ridge, Lasso (MAE, RMSE, R²).
"""
import numpy as np

from .base import BaseRegressor


class LinearRegression(BaseRegressor):
    def __init__(self):
        # TODO(E): tentukan hyperparameter
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
