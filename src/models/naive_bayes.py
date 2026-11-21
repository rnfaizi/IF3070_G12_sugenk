"""Naive Bayes (from scratch) untuk atribut kategorikal dan numerik.

Pemilik: D.
Pembanding: GaussianNB / CategoricalNB.
"""
import numpy as np

from .base import BaseClassifier


class NaiveBayes(BaseClassifier):
    def __init__(self):
        # TODO(D): tentukan hyperparameter
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NaiveBayes":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
