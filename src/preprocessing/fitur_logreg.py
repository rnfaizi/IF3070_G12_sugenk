import numpy as np

from ..models.logreg import LogisticRegression


class FiturLogReg:
    def __init__(self, n_bin=10, n_interaksi=40, random_state=42):
        self.n_bin = n_bin
        self.n_interaksi = n_interaksi
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        penyaring = LogisticRegression(penalty="l1", reg_lambda=1e-4, learning_rate=0.05, optimizer="adam", n_epochs=3000, tol=1e-7, random_state=self.random_state).fit(X, y)
        self.idx_interaksi_ = np.argsort(-np.abs(penyaring.weights_))[: self.n_interaksi]
        self.batas_ = {}
        for i in range(X.shape[1]):
            if len(np.unique(X[:, i])) > self.n_bin:
                self.batas_[i] = np.unique(np.quantile(X[:, i], np.linspace(0, 1, self.n_bin + 1)[1:-1]))
        mentah = self._mentah(X)
        self.mean_ = mentah.mean(axis=0)
        self.std_ = mentah.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def _mentah(self, X):
        bin_onehot = []
        for i, batas in self.batas_.items():
            nomor = np.digitize(X[:, i], batas)
            bin_onehot.extend(nomor == j for j in range(len(batas) + 1))
        idx = self.idx_interaksi_
        interaksi = [X[:, a] * X[:, b] for n, a in enumerate(idx) for b in idx[n + 1:]]
        return np.column_stack(bin_onehot + interaksi).astype(float)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.hstack([X, (self._mentah(X) - self.mean_) / self.std_])