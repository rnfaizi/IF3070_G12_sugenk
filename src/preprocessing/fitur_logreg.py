import numpy as np

from ..models.logreg import LogisticRegression


class FiturLogReg:
    def __init__(self, n_bin=10, n_interaksi=40, pangkat=False, encoding=False, n_bin_te=20, smoothing=20.0, random_state=42):
        self.n_bin = n_bin
        self.n_interaksi = n_interaksi
        self.pangkat = pangkat
        self.encoding = encoding
        self.n_bin_te = n_bin_te
        self.smoothing = smoothing
        self.random_state = random_state

    def fit(self, X, y):
        self._latih(X, y)
        return self

    def fit_transform(self, X, y):
        return self._latih(X, y)

    def _latih(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        penyaring = LogisticRegression(penalty="l1", reg_lambda=1e-4, learning_rate=0.05, optimizer="adam", n_epochs=3000, tol=1e-7, random_state=self.random_state).fit(X, y)
        self.idx_interaksi_ = np.argsort(-np.abs(penyaring.weights_))[: self.n_interaksi]
        self.batas_ = {}
        for i in range(X.shape[1]):
            if len(np.unique(X[:, i])) > self.n_bin:
                self.batas_[i] = np.unique(np.quantile(X[:, i], np.linspace(0, 1, self.n_bin + 1)[1:-1]))
        encoding_latih = self._latih_encoding(X, y) if self.encoding else []
        mentah = np.column_stack([self._mentah(X)] + encoding_latih)
        self.mean_ = mentah.mean(axis=0)
        self.std_ = mentah.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return np.hstack([X, (mentah - self.mean_) / self.std_])

    def _kode(self, x, i):
        return np.digitize(x, self.batas_te_[i]) if i in self.batas_te_ else x

    def _latih_encoding(self, X, y):
        self.idx_encoding_ = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) > 2]
        self.batas_te_ = {}
        for i in self.idx_encoding_:
            if len(np.unique(X[:, i])) > 130:
                self.batas_te_[i] = np.unique(np.quantile(X[:, i], np.linspace(0, 1, self.n_bin_te + 1)[1:-1]))
        self.rata_global_ = y.mean()
        self.frekuensi_, self.target_ = {}, {}
        lipatan = np.random.default_rng(self.random_state).integers(0, 5, len(y))
        frek_latih, te_latih = [], []
        for i in self.idx_encoding_:
            nilai, jumlah = np.unique(X[:, i], return_counts=True)
            self.frekuensi_[i] = (nilai, np.log(jumlah / len(y)), np.log(jumlah.min() / len(y) / 2))
            frek_latih.append(self._cari(X[:, i], *self.frekuensi_[i]))
            kode = self._kode(X[:, i], i)
            self.target_[i] = self._statistik(kode, y)
            oof = np.empty(len(y))
            for k in range(5):
                bagian = lipatan == k
                oof[bagian] = self._cari(kode[bagian], *self._statistik(kode[~bagian], y[~bagian]))
            te_latih.append(oof)
        return frek_latih + te_latih

    def _statistik(self, kode, y):
        nilai, invers, jumlah = np.unique(kode, return_inverse=True, return_counts=True)
        rata = np.bincount(invers, weights=y) / jumlah
        halus = (jumlah * rata + self.smoothing * self.rata_global_) / (jumlah + self.smoothing)
        return nilai, np.log(halus / (1 - halus)), np.log(self.rata_global_ / (1 - self.rata_global_))

    def _cari(self, x, nilai, isi, kosong):
        posisi = np.clip(np.searchsorted(nilai, x), 0, len(nilai) - 1)
        return np.where(nilai[posisi] == x, isi[posisi], kosong)

    def _mentah(self, X):
        bin_onehot = []
        for i, batas in self.batas_.items():
            nomor = np.digitize(X[:, i], batas)
            bin_onehot.extend(nomor == j for j in range(len(batas) + 1))
        idx = self.idx_interaksi_
        interaksi = [X[:, a] * X[:, b] for n, a in enumerate(idx) for b in idx[n + 1:]]
        pangkat = [X[:, i] ** k for k in (2, 3) for i in idx] if self.pangkat else []
        return np.column_stack(bin_onehot + interaksi + pangkat).astype(float)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        mentah = [self._mentah(X)]
        if self.encoding:
            mentah += [self._cari(X[:, i], *self.frekuensi_[i]) for i in self.idx_encoding_]
            mentah += [self._cari(self._kode(X[:, i], i), *self.target_[i]) for i in self.idx_encoding_]
        mentah = np.column_stack(mentah)
        return np.hstack([X, (mentah - self.mean_) / self.std_])