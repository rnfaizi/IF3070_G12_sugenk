"""Decision Tree Learning: C4.5 (from scratch).

Pemilik: B (inti pohon) dan A (threshold numerik, null, pruning).
Wajib menangani atribut numerik, kategorikal, dan null.
Pembanding: DecisionTreeClassifier(criterion="entropy", ccp_alpha=...).
"""
import numpy as np

from .base import BaseClassifier


class C45DecisionTree(BaseClassifier):
    def __init__(self):
        # TODO(B): tentukan hyperparameter
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> "C45DecisionTree":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
