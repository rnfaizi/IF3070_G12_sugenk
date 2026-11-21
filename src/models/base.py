"""Kelas dasar untuk semua model from scratch.

Kesepakatan interface:
- fit(X, y) -> self
- predict(X) -> np.ndarray
- predict_proba(X) -> np.ndarray   (khusus classifier)
- save(path) / load(path)          (load berupa classmethod)
- get_params() -> dict

Modul di src/models TIDAK boleh mengimpor scikit-learn.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseModel(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def get_params(self) -> dict:
        raise NotImplementedError

    def save(self, path: str) -> None:
        # TODO(A): sepakati format penyimpanan, lalu implementasikan di sini
        raise NotImplementedError

    @classmethod
    def load(cls, path: str) -> "BaseModel":
        # TODO(A): pasangan dari save()
        raise NotImplementedError


class BaseClassifier(BaseModel):
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...


class BaseRegressor(BaseModel):
    pass
