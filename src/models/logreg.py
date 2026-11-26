"""Logistic Regression (from scratch) dengan regularisasi L1, L2, dan Elastic Net.

Pemilik: C.
Pembanding: LogisticRegression(penalty="l1" / "l2" / "elasticnet", solver="saga").
"""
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

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError