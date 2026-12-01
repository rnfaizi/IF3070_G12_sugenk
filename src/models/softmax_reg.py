"""Softmax regression from scratch (NumPy), dipakai untuk imputasi posisi_utama.

Fungsi objektif (n baris, K kelas, W: (d, K), b: (K,), Y one-hot):

    P = softmax(XW + b)
    J(W, b) = -(1/n) sum_i log P[i, y_i] + (lambda_/2) ||W||^2      (b tidak diregularisasi)

    dJ/dW = (1/n) X^T (P - Y) + lambda_ W        dJ/db = (1/n) sum_i (P_i - Y_i)

Solver: gradient descent batch dengan akselerasi Nesterov (FISTA tanpa prox). Learning rate default
1/L dengan batas Lipschitz Bohning: Hessian <= 0.5 * (A^T A / n) (x) I_K, A = [1, X], sehingga
L <= 0.5 * lambda_max(A^T A / n) + lambda_.
"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class SoftmaxRegression(BaseClassifier):
    """Parameters
    ----------
    lambda_ : float   kekuatan L2 (bobot saja, intercept tidak).
    lr : float or None   None = 1/L (lihat docstring modul).
    epochs : int   jumlah iterasi maksimum (satu iterasi = satu langkah full batch).
    tol : float or None   berhenti kalau |J lama - J baru| < tol.
    nesterov : bool   pakai momentum Nesterov.
    """

    def __init__(self, lambda_: float = 1e-3, lr: float | None = None, epochs: int = 3000,
                 tol: float | None = 1e-9, nesterov: bool = True):
        self.lambda_ = float(lambda_)
        self.lr = lr
        self.epochs = int(epochs)
        self.tol = tol
        self.nesterov = nesterov

    def get_params(self) -> dict:
        return {"lambda_": self.lambda_, "lr": self.lr, "epochs": self.epochs,
                "tol": self.tol, "nesterov": self.nesterov}

    def _loss_grad(self, X, Y, W, b):
        P = _softmax(X @ W + b)
        n = len(X)
        loss = -float(np.sum(Y * np.log(np.maximum(P, 1e-300)))) / n + 0.5 * self.lambda_ * float(np.sum(W * W))
        R = (P - Y) / n
        return loss, X.T @ R + self.lambda_ * W, R.sum(axis=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(dict.fromkeys(y.tolist())), dtype=object)
        lookup = {c: k for k, c in enumerate(self.classes_.tolist())}
        idx = np.array([lookup[v] for v in y.tolist()])
        n, d = X.shape
        K = len(self.classes_)
        Y = np.zeros((n, K))
        Y[np.arange(n), idx] = 1.0

        if self.lr is None:
            A = np.hstack([np.ones((n, 1)), X])
            L = 0.5 * float(np.linalg.eigvalsh(A.T @ A / n).max()) + self.lambda_
            lr = 1.0 / L
        else:
            lr = float(self.lr)

        # Mulai dari log frekuensi kelas (prediksi awal = proporsi kelas).
        W = np.zeros((d, K))
        b = np.log(Y.mean(axis=0) + 1e-12)
        W_prev, b_prev, t = W, b, 1.0
        history = [self._loss_grad(X, Y, W, b)[0]]
        self.n_iter_ = self.epochs
        for it in range(1, self.epochs + 1):
            if self.nesterov:
                t_next = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
                mom = (t - 1) / t_next
                Wv, bv = W + mom * (W - W_prev), b + mom * (b - b_prev)
                t = t_next
            else:
                Wv, bv = W, b
            _, gW, gb = self._loss_grad(X, Y, Wv, bv)
            W_prev, b_prev = W, b
            W, b = Wv - lr * gW, bv - lr * gb
            history.append(self._loss_grad(X, Y, W, b)[0])
            if not np.isfinite(history[-1]):
                raise FloatingPointError(f"Loss divergen di iterasi {it}; turunkan lr.")
            if self.tol is not None and abs(history[-2] - history[-1]) < self.tol:
                self.n_iter_ = it
                break
        self.coef_, self.intercept_, self.loss_history_ = W, b, history
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model belum di-fit.")
        return _softmax(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
