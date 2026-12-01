"""Naive Bayes (from scratch) untuk atribut kategorikal dan numerik.

Pemilik: D.
Pembanding: GaussianNB / CategoricalNB.
"""
import numpy as np
import pickle
from pathlib import Path

from .base import BaseClassifier


class NaiveBayes(BaseClassifier):
    def __init__(self, tipe_fitur = None, alpha = 1, var_smoothing = 1e-9):
        self.tipe_fitur = tipe_fitur
        self.alpha = alpha
        self.var_smoothing = var_smoothing

    def get_params(self) -> dict:
        return {"tipe_fitur": self.tipe_fitur, "alpha": self.alpha, "var_smoothing": self.var_smoothing}
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "NaiveBayes":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        
        self.classes = np.unique(y)
        self.priors = np.log(np.array([len(y[y == c]) / len(y) for c in self.classes]))

        list_jenis = []
        if self.tipe_fitur is None:
            for i in range(X.shape[1]):
                list_jenis.append("numeric") 
        else:
            list_jenis = list(self.tipe_fitur)

        idx_categorical = []
        idx_numeric = []

        for i in range(len(list_jenis)):
            if list_jenis[i] == "categorical":
                idx_categorical.append(i)
            elif list_jenis[i] == "numeric":
                idx_numeric.append(i)

        self.list_idx_categorical = np.array(idx_categorical, dtype=int)
        self.list_idx_numeric = np.array(idx_numeric, dtype=int)

        X_num = X[:, self.list_idx_numeric]

        X_num_mean = []
        X_num_var = []

        if len(self.list_idx_numeric) > 0:
            for c in self.classes:
                X_num_mean.append(np.nanmean(X_num[y==c], axis = 0))
                X_num_var.append(np.nanvar(X_num[y==c], axis = 0))

            epsilon =  self.var_smoothing * np.max(np.nanvar(X_num, axis = 0))

            self.mean = np.array(X_num_mean)
            self.var = epsilon + np.array(X_num_var)

        if len(self.list_idx_categorical) > 0:
            self.kategori = []        
            self.prob_kategori = []   

            for j in self.list_idx_categorical:
                kolom = X[:, j]    
                kolom_bersih = kolom[~np.isnan(kolom)]
                kategori_j = np.unique(kolom_bersih)
                K = len(kategori_j)                          

                tabel_j = []
                for c in self.classes:
                    nilai_c = kolom[y == c]
                    nilai_c = nilai_c[~np.isnan(nilai_c)]
                    N = len(nilai_c)
                    hitungan = np.array([np.sum(nilai_c == v) for v in kategori_j])
                    tabel_j.append(np.log((hitungan + self.alpha) / (N + self.alpha * K)))

                self.kategori.append(kategori_j)
                self.prob_kategori.append(np.array(tabel_j))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        skor_log = np.zeros((X.shape[0], len(self.classes))) + self.priors

        if len(self.list_idx_numeric) > 0:
            kolom_numerik = X[:, self.list_idx_numeric]
            skor_gaussian = []
            for c in range(len(self.classes)):
                log_gaussian = -0.5 * np.log(2 * np.pi * self.var[c]) - (kolom_numerik - self.mean[c]) ** 2 / (2 * self.var[c])
                skor_gaussian.append(np.nansum(log_gaussian, axis = 1))
            skor_log += np.array(skor_gaussian).T

        if len(self.list_idx_categorical) > 0:
            for idx_cat, h in enumerate(self.list_idx_categorical):
                for i in range(X.shape[0]):
                    if X[i, h] in self.kategori[idx_cat]:
                        skor_log[i] += self.prob_kategori[idx_cat][:, np.where(self.kategori[idx_cat] == X[i, h])[0][0]]

        skor_log = np.exp(skor_log - np.max(skor_log, axis = 1, keepdims = True))
        return skor_log / np.sum(skor_log, axis = 1, keepdims = True)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[np.argmax(self.predict_proba(X), axis = 1)]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents = True, exist_ok = True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "NaiveBayes":
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f"{path} bukan model NaiveBayes")
        return model
