"""Linear Regression (from scratch) dengan gradient descent dan regularisasi L1/L2.

Pemilik: E.
Pembanding: LinearRegression, Ridge, Lasso (MAE, RMSE, R²).

Fungsi objektif (n = jumlah baris, w = bobot, b = intercept):

    J(w, b) = (1/2n) ||Xw + b - y||^2 + penalti(w)

    penalti None : 0
    penalti "l2" : (lambda_/2) ||w||^2
    penalti "l1" : lambda_ ||w||_1

Intercept b TIDAK diregularisasi. b hanya menggeser prediksi ke level rata-rata target
(sekitar 65.7 untuk rating). Kalau b ikut diregularisasi, model dipaksa menarik b ke 0, padahal
nilai 0 tidak punya makna khusus. Akibatnya prediksi bias dan hasilnya bergantung pada pergeseran
(offset) y.

Gradien bagian kuadrat (r = Xw + b - y, residual):
    dJ/dw = (1/n) X^T r          dJ/db = (1/n) sum(r)
    L2 menambah  lambda_ * w     (turunan (lambda_/2)||w||^2)
    L1 menambah  lambda_ * sign(w)   (subgradien |w|; sign(0) = 0 dipilih dari [-1, 1])

Konversi skala regularisasi ke scikit-learn (dipakai di notebook regresi):
    Ridge sklearn : ||y - Xw - b||^2 + alpha ||w||^2
        objektif kita x 2n = ||Xw + b - y||^2 + n*lambda_ ||w||^2   ->  alpha = n * lambda_
    Lasso sklearn : (1/2n) ||y - Xw - b||^2 + alpha ||w||_1
        identik dengan objektif kita                               ->  alpha = lambda_
Mengalikan objektif dengan konstanta positif tidak mengubah titik minimumnya, jadi bobot optimalnya sama.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import SEED
from .base import BaseRegressor


class LinearRegression(BaseRegressor):
    """Regresi linear dengan solver gradient descent (batch / mini-batch) atau normal equation.

    Parameters
    ----------
    solver : {"batch", "minibatch", "normal"}
        "batch" memakai seluruh data per update, "minibatch" memakai potongan berukuran batch_size
        (urutan diacak tiap epoch), "normal" menyelesaikan persamaan normal secara langsung.
    penalty : {None, "l2", "l1"}
    lambda_ : float
        Kekuatan regularisasi (lihat docstring modul untuk bentuk penaltinya).
    l1_method : {"subgradient", "proximal"}
        Cara menangani L1 di gradient descent. "proximal" = ISTA (soft-thresholding).
    lr : float
        Learning rate.
    epochs : int
        Jumlah maksimum epoch (satu epoch = satu kali melewati seluruh data).
    batch_size : int
        Ukuran mini-batch (hanya untuk solver "minibatch").
    tol : float or None
        Berhenti lebih awal kalau |J(epoch sebelumnya) - J(epoch ini)| < tol. None = tidak pernah.
    random_state : int
        Seed untuk np.random.default_rng (pengacakan mini-batch).
    """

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

    # ------------------------------------------------------------------ objektif & gradien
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
        """Gradien J terhadap (w, b) pada (mini-)batch X, y.

        Untuk L1 proximal, gradien yang dikembalikan hanya bagian kuadratnya; penalti L1
        ditangani terpisah oleh soft-thresholding di _step.
        """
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
        """Operator proximal L1: prox_{t||.||_1}(z) = sign(z) * max(|z| - t, 0)."""
        return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)

    def _step(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
        grad_w, grad_b = self._gradient(X, y, w, b)
        w = w - self.lr * grad_w
        b = b - self.lr * grad_b
        if self.penalty == "l1" and self.l1_method == "proximal":
            # ISTA (Iterative Shrinkage-Thresholding Algorithm): langkah gradien pada bagian
            # kuadrat, lalu proximal L1 dengan ambang lr * lambda_. Intercept tidak di-threshold.
            # Sumber: Beck & Teboulle (2009), "A Fast Iterative Shrinkage-Thresholding Algorithm
            # for Linear Inverse Problems", SIAM J. Imaging Sciences 2(1); dan Parikh & Boyd
            # (2014), "Proximal Algorithms", Found. Trends Optim. 1(3), bagian 6.5.2.
            w = self._soft_threshold(w, self.lr * self.lambda_)
        return w, b

    # ------------------------------------------------------------------ fit / predict
    def _fit_normal(self, X: np.ndarray, y: np.ndarray) -> None:
        """Persamaan normal dengan kolom 1 untuk intercept: A = [1, X], theta = [b, w].

        Turunan J = 0 memberi (A^T A + n*lambda_*D) theta = A^T y, dengan D = diag(0, 1, ..., 1).
        Elemen D untuk intercept = 0, jadi intercept tidak diregularisasi.
        Tanpa penalti dipakai lstsq (stabil walau A^T A singular); dengan L2 matriksnya definit
        positif sehingga np.linalg.solve aman. Invers matriks tidak pernah dihitung.
        """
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
        b = float(y.mean())  # mulai dari rata-rata target supaya konvergen lebih cepat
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

    # ------------------------------------------------------------------ simpan / muat
    # CATATAN: override sementara. BaseModel.save/load masih TODO milik A. Kalau A sudah menetapkan
    # format bersama, sesuaikan dua method ini (atau hapus kalau base sudah cukup).
    # Format: <path>.npz untuk bobot (coef_, intercept_, loss_history_) dan <path>.json untuk params.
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
