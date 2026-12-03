"""Linear Regression from scratch dengan regularisasi L1/L2.

Loss MSE/2 + penalti pada bobot; intercept tidak diregularisasi.
Setara sklearn: Ridge alpha = n * lambda_, Lasso alpha = lambda_.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import SEED
from .base import BaseRegressor


class LinearRegression(BaseRegressor):
    """solver: batch, minibatch, atau normal. penalty: None, l1, atau l2.
    l1_method: subgradient atau proximal (ISTA)."""

    def __init__(self, solver: str = "batch", penalty: str | None = None, lambda_: float = 0.0,
                 l1_method: str = "subgradient", lr: float = 0.01, epochs: int = 1000,
                 batch_size: int = 64, tol: float | None = 1e-7, random_state: int = SEED):
        if solver not in ("batch", "minibatch", "normal"):
            raise ValueError(f"solver tidak dikenal: {solver}")
        if penalty not in (None, "l1", "l2"):
            raise ValueError(f"penalty tidak dikenal: {penalty}")
        if l1_method not in ("subgradient", "proximal"):
            raise ValueError(f"l1_method tidak dikenal: {l1_method}")
        if solver == "normal" and penalty == "l1":
            raise ValueError("L1 tidak punya solusi tertutup; pakai solver 'batch' atau 'minibatch'.")
        self.solver = solver
        self.penalty = penalty
        self.lambda_ = float(lambda_)
        self.l1_method = l1_method
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.tol = tol
        self.random_state = random_state

    def _penalty_value(self, w: np.ndarray) -> float:
        if self.penalty == "l2":
            return 0.5 * self.lambda_ * float(w @ w)
        if self.penalty == "l1":
            return self.lambda_ * float(np.abs(w).sum())
        return 0.0

    def _loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        r = X @ w + b - y
        return 0.5 * float(r @ r) / len(y) + self._penalty_value(w)

    def _gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
        r = X @ w + b - y
        grad_w = X.T @ r / len(y)
        grad_b = float(r.mean())
        if self.penalty == "l2":
            grad_w = grad_w + self.lambda_ * w
        elif self.penalty == "l1" and self.l1_method == "subgradient":
            grad_w = grad_w + self.lambda_ * np.sign(w)
        return grad_w, grad_b

    @staticmethod
    def _soft_threshold(z: np.ndarray, t: float) -> np.ndarray:
        return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)

    def _step(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
        grad_w, grad_b = self._gradient(X, y, w, b)
        w = w - self.lr * grad_w
        b = b - self.lr * grad_b
        if self.penalty == "l1" and self.l1_method == "proximal":
            w =self._soft_threshold(w, self.lr * self.lambda_)
        return w, b

    def _fit_normal(self, X: np.ndarray, y: np.ndarray) -> None:
        """(A^T A + n*lambda_*D) theta = A^T y, A = [1, X], D = diag(0, 1, ..., 1)."""
        n, d = X.shape
        A = np.hstack([np.ones((n, 1)), X])
        if self.penalty == "l2" and self.lambda_ > 0:
            D = np.eye(d + 1)
            D[0, 0] = 0.0
            theta = np.linalg.solve(A.T @ A + n * self.lambda_ * D, A.T @ y)
        else:
            theta = np.linalg.lstsq(A, y, rcond=None)[0]
        self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        self.loss_history_ = [self._loss(X, y, self.coef_, self.intercept_)]
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X harus 2D dan jumlah barisnya sama dengan y.")
        if self.solver == "normal":
            self._fit_normal(X, y)
            return self

        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        w = np.zeros(d)
        b = float(y.mean())
        history = [self._loss(X, y, w, b)]
        self.n_iter_ = self.epochs
        for epoch in range(1, self.epochs + 1):
            if self.solver == "batch":
                w, b = self._step(X, y, w, b)
            else:
                order = rng.permutation(n)
                for start in range(0, n, self.batch_size):
                    idx = order[start:start + self.batch_size]
                    w, b = self._step(X[idx], y[idx], w, b)
            history.append(self._loss(X, y, w, b))
            if not np.isfinite(history[-1]):
                raise FloatingPointError(f"Loss divergen di epoch {epoch}; turunkan lr (sekarang {self.lr}).")
            if self.tol is not None and abs(history[-2] - history[-1]) < self.tol:
                self.n_iter_ = epoch
                break
        self.coef_, self.intercept_ = w, b
        self.loss_history_ = history
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model belum di-fit.")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def get_params(self) -> dict:
        return {"solver": self.solver, "penalty": self.penalty, "lambda_": self.lambda_,
                "l1_method": self.l1_method, "lr": self.lr, "epochs": self.epochs,
                "batch_size": self.batch_size, "tol": self.tol, "random_state": self.random_state}

    def save(self, path: str) -> None:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model belum di-fit.")
        base = Path(path).with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez(base.with_suffix(".npz"), coef=self.coef_, intercept=np.array(self.intercept_),
                 loss_history=np.asarray(self.loss_history_), n_iter=np.array(self.n_iter_))
        meta = {"class": type(self).__name__, "params": self.get_params()}
        base.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "LinearRegression":
        base = Path(path).with_suffix("")
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("class") != cls.__name__:
            raise ValueError(f"File berisi {meta.get('class')}, bukan {cls.__name__}.")
        model = cls(**meta["params"])
        with np.load(base.with_suffix(".npz")) as data:
            model.coef_ = data["coef"]
            model.intercept_ = float(data["intercept"])
            model.loss_history_ = data["loss_history"].tolist()
            model.n_iter_ = int(data["n_iter"])
        return model
