"""Logistic Regression (from scratch) dengan regularisasi L1, L2, dan Elastic Net.

Pemilik: C.
Pembanding: LogisticRegression(penalty="l1" / "l2" / "elasticnet", solver="saga").
"""
import pickle
from pathlib import Path
import numpy as np

from .base import BaseClassifier


class LogisticRegression(BaseClassifier):
    def __init__(
        self,
        penalty="l2",
        reg_lambda=0.01,
        l1_ratio=0.5,
        learning_rate=0.1,
        n_epochs=1000,
        batch_size=None,
        tol=1e-6,
        class_weight=None,
        random_state=42,
        record_history=False,
        optimizer="gd",
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        self.penalty = penalty
        self.reg_lambda = reg_lambda
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.class_weight = class_weight
        self.random_state = random_state
        self.record_history = record_history
        self.optimizer = optimizer
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weights_ = None
        self.bias_ = 0.0
        self.loss_history_ = []
        self.param_history_ = []

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def get_params(self):
        return {
            "penalty": self.penalty,
            "reg_lambda": self.reg_lambda,
            "l1_ratio": self.l1_ratio,
            "learning_rate": self.learning_rate,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "tol": self.tol,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "optimizer": self.optimizer,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
        }

    def _sample_weights(self, y):
        if self.class_weight is None:
            return np.ones(len(y))
        if self.class_weight == "balanced":
            n = len(y)
            n_pos = np.sum(y == 1)
            n_neg = n - n_pos
            w_pos = n / (2.0 * n_pos)
            w_neg = n / (2.0 * n_neg)
        else:
            w_neg = self.class_weight.get(0, 1.0)
            w_pos = self.class_weight.get(1, 1.0)
        return np.where(y == 1, w_pos, w_neg)

    def _penalty_value(self, w):
        if self.penalty == "l2":
            return 0.5 * self.reg_lambda * np.sum(w ** 2)
        if self.penalty == "l1":
            return self.reg_lambda * np.sum(np.abs(w))
        if self.penalty == "elasticnet":
            r = self.l1_ratio
            return self.reg_lambda * (r * np.sum(np.abs(w)) + 0.5 * (1 - r) * np.sum(w ** 2))
        return 0.0

    def _penalty_grad(self, w):
        if self.penalty == "l2":
            return self.reg_lambda * w
        if self.penalty == "l1":
            return self.reg_lambda * np.sign(w)
        if self.penalty == "elasticnet":
            r = self.l1_ratio
            return self.reg_lambda * (r * np.sign(w) + (1 - r) * w)
        return np.zeros_like(w)

    def _loss(self, X, y, sw, w, b):
        p = np.clip(self._sigmoid(X @ w + b), 1e-15, 1 - 1e-15)
        log_loss = -np.sum(sw * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(sw)
        return log_loss + self._penalty_value(w)

    def _gradient(self, X, y, sw, w, b):
        err = sw * (self._sigmoid(X @ w + b) - y)
        total = np.sum(sw)
        grad_w = X.T @ err / total + self._penalty_grad(w)
        grad_b = np.sum(err) / total
        return grad_w, grad_b

    def _langkah(self, gw, gb):
        if self.optimizer == "adam":
            # Adam diadaptasi dari D. P. Kingma dan J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015 (Algorithm 1)
            self._t += 1
            self._m_w = self.beta1 * self._m_w + (1 - self.beta1) * gw
            self._v_w = self.beta2 * self._v_w + (1 - self.beta2) * gw ** 2
            self._m_b = self.beta1 * self._m_b + (1 - self.beta1) * gb
            self._v_b = self.beta2 * self._v_b + (1 - self.beta2) * gb ** 2
            koreksi1 = 1 - self.beta1 ** self._t
            koreksi2 = 1 - self.beta2 ** self._t
            gw = (self._m_w / koreksi1) / (np.sqrt(self._v_w / koreksi2) + self.epsilon)
            gb = (self._m_b / koreksi1) / (np.sqrt(self._v_b / koreksi2) + self.epsilon)
        self.weights_ -= self.learning_rate * gw
        self.bias_ -= self.learning_rate * gb

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        sw = self._sample_weights(y)
        batch = n if self.batch_size is None else self.batch_size
        self.weights_ = np.zeros(d)
        self.bias_ = 0.0
        self._t = 0
        self._m_w = np.zeros(d)
        self._v_w = np.zeros(d)
        self._m_b = 0.0
        self._v_b = 0.0
        self.loss_history_ = []
        self.param_history_ = []
        prev_loss = np.inf
        for epoch in range(self.n_epochs):
            idx = rng.permutation(n) if batch < n else np.arange(n)
            for start in range(0, n, batch):
                part = idx[start:start + batch]
                gw, gb = self._gradient(X[part], y[part], sw[part], self.weights_, self.bias_)
                self._langkah(gw, gb)
            loss = self._loss(X, y, sw, self.weights_, self.bias_)
            self.loss_history_.append(loss)
            if self.record_history:
                self.param_history_.append(np.concatenate(([self.bias_], self.weights_)))
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        self.n_iter_ = epoch + 1
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = self._sigmoid(X @ self.weights_ + self.bias_)
        return np.column_stack((1 - p, p))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f"Isi file {path} bukan {cls.__name__}")
        return model