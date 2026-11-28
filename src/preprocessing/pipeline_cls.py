"""Pipeline preprocessing untuk dataset klasifikasi (phishing).

Cara pakai:
    pipe = ClassificationPipeline().fit(train)              # belajar HANYA dari train

    X_tree, kolom_tree = pipe.transform_tree(train)          # untuk DTL dan Naive Bayes
    X_lin,  kolom_lin  = pipe.transform_linear(train)        # untuk Logistic Regression

    X_tree_test, _ = pipe.transform_tree(test)               # test memakai hasil fit dari train
    X_lin_test,  _ = pipe.transform_linear(test)

Dua bentuk keluaran:
- transform_tree  : 80 fitur, NaN DIBIARKAN (DTL dan NB menangani NaN sendiri), tanpa skala.
- transform_linear: 80 fitur + 5 kolom penanda, tanpa NaN, log1p pada fitur miring, distandarisasi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


KOLOM_DIBUANG = ["id", "target", "rata_kata_path"]

# Kamus data: -1 berarti "tidak tersedia"
KOLOM_KODE_MINUS_SATU = ["usia_domain", "durasi_registrasi_domain"]

# Peringkat: 0 berarti "tidak ada peringkat" (bukan peringkat terbaik)
KOLOM_PERINGKAT = ["lalu_lintas_web", "peringkat_halaman"]

# Kamus data menyebut biner, tetapi data berisi 0-3 -> diubah menjadi (nilai > 0)
KOLOM_JADI_BINER = ["laporan_statistik"]

# Selisih proporsi phishing antara baris hilang dan terisi >= 5 poin persen
KOLOM_PENANDA = [
    "peringkat_halaman",
    "lalu_lintas_web",
    "durasi_registrasi_domain",
    "jumlah_garis_miring",
    "usia_domain",
]

# Skewness > 2 di data train (EDA Langkah 6), tanpa rata_kata_path yang dibuang
KOLOM_LOG = [
    "jumlah_css_eksternal", "pengulangan_karakter", "jumlah_persen", "kata_terpanjang_mentah",
    "kata_terpanjang_path", "durasi_registrasi_domain", "jumlah_hyperlink", "rata_kata_mentah",
    "panjang_url", "jumlah_garis_bawah", "jumlah_sama_dengan", "rasio_digit_host",
    "panjang_hostname", "panjang_kata_mentah", "jumlah_tanda_hubung", "kata_terpendek_path",
    "rasio_error_eksternal", "jumlah_titik", "lalu_lintas_web", "kata_terpendek_mentah",
    "rasio_redirect_eksternal", "rasio_digit_url", "jumlah_garis_miring", "kata_terpendek_host",
]

# Koreksi pengelompokan tipe fitur (EDA Langkah 5)
PINDAH_KE_DISKRET = [
    "jumlah_tilde", "jumlah_bintang", "jumlah_garis_miring_ganda", "jumlah_redirect_eksternal",
]
BATAS_DISKRET = 15


class ClassificationPipeline:
    """Preprocessing data phishing. fit() hanya boleh dipanggil dengan data train."""

    @staticmethod
    def _bersihkan(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()  # jangan mengubah DataFrame milik pemanggil
        df = df.drop(columns=[k for k in KOLOM_DIBUANG if k in df.columns])
        for kolom in KOLOM_KODE_MINUS_SATU:
            df[kolom] = df[kolom].replace(-1, np.nan)
        for kolom in KOLOM_JADI_BINER:
            df[kolom] = (df[kolom] > 0).astype(float)
        return df.astype(float)


    def fit(self, train: pd.DataFrame) -> "ClassificationPipeline":
        data = self._bersihkan(train)

        # Urutan kolom keluaran dikunci dari train
        self.kolom_ = list(data.columns)

        # Kelompok tipe fitur (untuk Naive Bayes)
        self.kelompok_ = self._kelompokkan_fitur(data)

        self.pengganti_peringkat_ = {
            kolom: data[kolom].max() + 1 for kolom in KOLOM_PERINGKAT
        }
        data = self._ganti_nol_peringkat(data)
        self.median_ = data.median()
        data = self._isi_dan_log(data)
        data = self._tambah_penanda(data, sumber=self._bersihkan(train))
        self.kolom_linear_ = list(data.columns)
        self.mean_ = data.mean()
        std = data.std(ddof=0)
        self.std_ = std.replace(0, 1.0)
        return self

    # Keluaran untuk DTL dan Naive Bayes
    def transform_tree(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        self._cek_sudah_fit()
        data = self._bersihkan(df)[self.kolom_]
        return data.to_numpy(dtype=float), list(self.kolom_)

    # Keluaran untuk Logistic Regression
    def transform_linear(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        self._cek_sudah_fit()
        bersih = self._bersihkan(df)[self.kolom_]
        data = self._ganti_nol_peringkat(bersih)
        data = self._isi_dan_log(data)
        data = self._tambah_penanda(data, sumber=bersih)
        data = data[self.kolom_linear_]
        data = (data - self.mean_[self.kolom_linear_]) / self.std_[self.kolom_linear_]
        return data.to_numpy(dtype=float), list(self.kolom_linear_)

    @property
    def feature_types(self) -> list[str]:
        """Untuk C45DecisionTree: semua fitur phishing diperlakukan sebagai 'numeric'."""
        self._cek_sudah_fit()
        return ["numeric"] * len(self.kolom_)

    # Helper
    def _ganti_nol_peringkat(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        for kolom, pengganti in self.pengganti_peringkat_.items():
            data.loc[data[kolom] == 0, kolom] = pengganti
        return data

    def _isi_dan_log(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.fillna(self.median_)
        for kolom in KOLOM_LOG:
            data[kolom] = np.log1p(data[kolom])
        return data

    @staticmethod
    def _tambah_penanda(data: pd.DataFrame, sumber: pd.DataFrame) -> pd.DataFrame:
        """Kolom penanda dihitung dari data SEBELUM diisi/diganti (sumber)."""
        data = data.copy()
        for kolom in KOLOM_PENANDA:
            if kolom in KOLOM_PERINGKAT:
                hilang = sumber[kolom] == 0
            else:
                hilang = sumber[kolom].isna()
            data[f"{kolom}_hilang"] = hilang.astype(float).to_numpy()
        return data

    @staticmethod
    def _kelompokkan_fitur(data: pd.DataFrame) -> dict[str, list[str]]:
        jumlah_unik = data.nunique()
        isi_bulat = data.apply(lambda kolom: (kolom.dropna() % 1 == 0).all())
        biner = [k for k in data.columns if jumlah_unik[k] == 2 and k not in PINDAH_KE_DISKRET]
        diskret = [
            k for k in data.columns
            if k not in biner and isi_bulat[k] and jumlah_unik[k] <= BATAS_DISKRET
        ]
        kontinu = [k for k in data.columns if k not in biner and k not in diskret]
        return {"biner": biner, "diskret": diskret, "kontinu": kontinu}

    def _cek_sudah_fit(self) -> None:
        if not hasattr(self, "kolom_"):
            raise RuntimeError("Panggil fit(train) terlebih dahulu.")