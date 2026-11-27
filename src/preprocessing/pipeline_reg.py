"""Pipeline preprocessing untuk dataset regresi (rating pemain).

Pemilik: E.
Aturan: fit() hanya pada data train; transform() dipakai untuk train dan test.
Saat cross-validation, pipeline di-fit ulang di setiap fold train.

Urutan langkah (alasan tiap langkah ada di src/eda_regresi.ipynb):
1. Pembersihan ringan: level_liga dibulatkan (aslinya ordinal 1-4 + noise), tipe_badan diambil
   bentuk badannya saja (rentang tinggi redundan dengan tinggi_cm), kolom uang di-log1p dan
   diberi flag nilai nol.
2. Imputasi posisi_utama: aturan kiper (rata-rata kiper_* > 40) lalu nearest centroid untuk
   sisanya, ditambah flag posisi_null.
3. Imputasi numerik: median global atau median per posisi (statistik dari train).
4. Standarisasi numerik (mean/std dari train) dan one-hot kategorikal.
5. Opsional: interaksi posisi/kelompok x atribut numerik, dan seleksi fitur berbasis korelasi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_MAP = {
    "Kiper": "Kiper",
    "Bek Kanan": "Bek", "Bek Kiri": "Bek", "Bek Tengah": "Bek",
    "Gelandang Bertahan": "Gelandang", "Gelandang Kanan": "Gelandang", "Gelandang Kiri": "Gelandang",
    "Gelandang Serang": "Gelandang", "Gelandang Tengah": "Gelandang",
    "Penyerang Sayap Kanan": "Penyerang", "Penyerang Sayap Kiri": "Penyerang",
    "Penyerang Tengah": "Penyerang",
}
MONEY_COLS = ["nilai_pasar", "gaji", "klausul_pelepasan"]
ZERO_FLAG_COLS = ["nilai_pasar", "gaji"]  # klausul_pelepasan tidak pernah bernilai 0
# Kolom profil/finansial: tidak dipakai untuk menebak posisi (tidak mencerminkan peran di lapangan).
NON_SKILL_COLS = {"potensi", "usia", "tinggi_cm", "berat_kg", "level_liga",
                  "reputasi_internasional", *MONEY_COLS}
DROP_COLS = {"id", "target"}
KIPER_THRESHOLD = 40.0


class RegressionPipeline:
    """Preprocessing dataset rating pemain menjadi matriks NumPy.

    Parameters
    ----------
    num_impute : {"median", "median_posisi"}
        Median global, atau median per posisi_utama (hasil imputasi) dengan fallback median global.
    body_na : {"kategori", "modus"}
        Isi bentuk badan yang null dengan kategori sendiri ("NA") atau modus train.
    cat_position : {"posisi", "kelompok"}
        Kategori yang di-one-hot sebagai efek utama: 12 posisi atau 4 kelompok.
    interaction : {None, "posisi", "kelompok"}
        Tambah fitur numerik x indikator kategori untuk SEMUA kategori (tanpa drop). Fitur ini
        kolinear dengan efek utama, jadi model WAJIB pakai regularisasi L2 (atau solver lstsq).
    min_abs_corr : float or None
        Kalau diisi, buang fitur dengan |korelasi Pearson dengan target| < nilai ini (dihitung di
        train). None = seleksi fitur dimatikan.
    """

    def __init__(self, num_impute: str = "median", body_na: str = "kategori",
                 cat_position: str = "posisi", interaction: str | None = None,
                 min_abs_corr: float | None = None):
        assert num_impute in ("median", "median_posisi")
        assert body_na in ("kategori", "modus")
        assert cat_position in ("posisi", "kelompok")
        assert interaction in (None, "posisi", "kelompok")
        self.num_impute = num_impute
        self.body_na = body_na
        self.cat_position = cat_position
        self.interaction = interaction
        self.min_abs_corr = min_abs_corr

    def get_params(self) -> dict:
        return {"num_impute": self.num_impute, "body_na": self.body_na,
                "cat_position": self.cat_position, "interaction": self.interaction,
                "min_abs_corr": self.min_abs_corr}

    # ------------------------------------------------------------------ langkah 1: pembersihan
    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """Transformasi tanpa statistik (aman dipanggil sebelum/ sesudah fit)."""
        out = df.copy()
        out["level_liga"] = out["level_liga"].round()
        out["bentuk_badan"] = out["tipe_badan"].str.extract(r"^(\w+)", expand=False)
        for c in ZERO_FLAG_COLS:
            # NaN dianggap "bukan nol"; nilai NaN-nya sendiri diimputasi nanti.
            out[f"{c}_nol"] = (out[c] == 0).astype(float)
        for c in MONEY_COLS:
            out[c] = np.log1p(out[c])  # log1p(0) = 0, jadi nilai 0 aman
        return out

    # ------------------------------------------------------------------ langkah 2: posisi
    def _guess_positions(self, df: pd.DataFrame) -> np.ndarray:
        """Tebak posisi SEMUA baris (dipakai untuk imputasi dan untuk mengukur akurasi tebakan)."""
        S = df[self.skill_cols_].astype(float).fillna(self.skill_median_)
        is_gk = S[self.kiper_cols_].mean(axis=1).to_numpy() > KIPER_THRESHOLD
        Z = ((S - self.skill_mean_) / self.skill_std_).to_numpy()
        # Jarak Euklides kuadrat ke setiap centroid posisi lapangan (Kiper sudah ditangani aturan).
        dist = ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        guess = self.centroid_labels_[dist.argmin(axis=1)]
        return np.where(is_gk, "Kiper", guess).astype(object)

    def guess_positions(self, df: pd.DataFrame) -> np.ndarray:
        """Tebakan posisi untuk setiap baris df mentah, mengabaikan posisi_utama aslinya."""
        return self._guess_positions(self._clean(df))

    def impute_positions(self, df: pd.DataFrame) -> np.ndarray:
        """posisi_utama dengan null diganti tebakan. Dipakai juga untuk model per posisi/kelompok."""
        pos = df["posisi_utama"].to_numpy(dtype=object)
        null = pd.isna(df["posisi_utama"]).to_numpy()
        if null.any():
            pos = pos.copy()
            pos[null] = self.guess_positions(df.loc[null])
        return pos

    # ------------------------------------------------------------------ fit / transform
    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None) -> "RegressionPipeline":
        """Pelajari semua statistik dari df (data train). y dibutuhkan hanya untuk min_abs_corr;
        kalau None dan df punya kolom 'target', kolom itu yang dipakai."""
        d = self._clean(df)
        num_cols = [c for c in df.select_dtypes("number").columns if c not in DROP_COLS]
        # level_liga hanya dipakai sebagai one-hot (hubungannya dengan target tidak linear).
        self.num_cols_ = [c for c in num_cols if c != "level_liga"] + [f"{c}_nol" for c in ZERO_FLAG_COLS]
        self.skill_cols_ = [c for c in num_cols if c not in NON_SKILL_COLS]
        self.kiper_cols_ = [c for c in self.skill_cols_ if c.startswith("kiper_")]

        # Centroid posisi lapangan di ruang atribut terstandarisasi (statistik train).
        S = d[self.skill_cols_].astype(float)
        self.skill_median_ = S.median()
        S = S.fillna(self.skill_median_)
        self.skill_mean_, self.skill_std_ = S.mean(), S.std().replace(0, 1.0)
        Z = (S - self.skill_mean_) / self.skill_std_
        known = d["posisi_utama"].notna() & (d["posisi_utama"] != "Kiper")
        cent = Z[known].groupby(d.loc[known, "posisi_utama"]).mean()
        self.centroid_labels_ = cent.index.to_numpy(dtype=object)
        self.centroids_ = cent.to_numpy()

        pos = self.impute_positions(df)

        # Statistik imputasi numerik.
        N = d[self.num_cols_].astype(float)
        self.num_median_ = N.median()
        if self.num_impute == "median_posisi":
            self.num_median_pos_ = N.groupby(pos).median()

        # Kategori (diurutkan supaya deterministik). Efek utama memakai drop-first (kategori
        # pertama jadi referensi) agar tidak kolinear dengan intercept (dummy variable trap).
        cat = self._cat_position_values(pos)
        bentuk = self._fill_body(d["bentuk_badan"], fit=True)
        self.categories_ = {
            "pos": sorted(pd.unique(cat)),
            "kaki_dominan": sorted(d["kaki_dominan"].dropna().unique()),
            "bentuk_badan": sorted(bentuk.unique()),
            "level_liga": sorted(d["level_liga"].dropna().unique()),
        }
        self.kaki_mode_ = d["kaki_dominan"].mode().iloc[0]
        self.level_median_ = float(d["level_liga"].median())

        # Standarisasi numerik dihitung setelah imputasi.
        N = self._impute_numeric(N, pos)
        self.num_mean_, self.num_std_ = N.mean(), N.std().replace(0, 1.0)

        self.keep_ = None
        X, names = self._build(df)
        if self.min_abs_corr is not None:
            y = df["target"].to_numpy(dtype=float) if y is None else np.asarray(y, dtype=float)
            Xc, yc = X - X.mean(axis=0), y - y.mean()
            denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
            corr = np.divide(Xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0)
            self.keep_ = np.abs(corr) >= self.min_abs_corr
            names = [n for n, k in zip(names, self.keep_) if k]
        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Ubah df mentah menjadi (X, feature_names) memakai statistik hasil fit()."""
        X, names = self._build(df)
        if self.keep_ is not None:
            X = X[:, self.keep_]
            names = [n for n, k in zip(names, self.keep_) if k]
        return X, names

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray | None = None):
        return self.fit(df, y).transform(df)

    # ------------------------------------------------------------------ helper
    def _cat_position_values(self, pos: np.ndarray) -> np.ndarray:
        if self.cat_position == "kelompok":
            return np.array([GROUP_MAP[p] for p in pos], dtype=object)
        return pos

    def _fill_body(self, s: pd.Series, fit: bool = False) -> pd.Series:
        if self.body_na == "kategori":
            return s.fillna("NA")
        if fit:
            self.body_mode_ = s.mode().iloc[0]
        return s.fillna(self.body_mode_)

    def _impute_numeric(self, N: pd.DataFrame, pos: np.ndarray) -> pd.DataFrame:
        if self.num_impute == "median_posisi":
            # Median per posisi untuk setiap baris; posisi tanpa statistik -> median global.
            per_row = self.num_median_pos_.reindex(pos).set_axis(N.index)
            N = N.fillna(per_row)
        return N.fillna(self.num_median_)

    @staticmethod
    def _one_hot(values: np.ndarray, categories: list, prefix: str, drop_first: bool):
        cats = categories[1:] if drop_first else categories
        M = np.column_stack([(values == c).astype(float) for c in cats]) if cats else np.empty((len(values), 0))
        return M, [f"{prefix}={c}" for c in cats]

    def _build(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        d = self._clean(df)
        pos = self.impute_positions(df)

        N = self._impute_numeric(d[self.num_cols_].astype(float), pos)
        Nz = ((N - self.num_mean_) / self.num_std_).to_numpy()
        blocks, names = [Nz], list(self.num_cols_)

        blocks.append(pd.isna(df["posisi_utama"]).to_numpy(dtype=float)[:, None])
        names.append("posisi_null")

        cat = self._cat_position_values(pos)
        kaki = d["kaki_dominan"].fillna(self.kaki_mode_).to_numpy(dtype=object)
        bentuk = self._fill_body(d["bentuk_badan"]).to_numpy(dtype=object)
        level = d["level_liga"].fillna(self.level_median_).to_numpy()
        for values, key, prefix in [(cat, "pos", self.cat_position), (kaki, "kaki_dominan", "kaki_dominan"),
                                    (bentuk, "bentuk_badan", "bentuk_badan"), (level, "level_liga", "level_liga")]:
            M, n = self._one_hot(values, self.categories_[key], prefix, drop_first=True)
            blocks.append(M)
            names += n

        if self.interaction is not None:
            inter_vals = np.array([GROUP_MAP[p] for p in pos], dtype=object) if self.interaction == "kelompok" else pos
            inter_cats = sorted(set(GROUP_MAP.values())) if self.interaction == "kelompok" else sorted(GROUP_MAP)
            # Semua kategori (tanpa drop): bobot interaksi = deviasi tiap posisi dari bobot bersama.
            ind, ind_names = self._one_hot(inter_vals, inter_cats, self.interaction, drop_first=False)
            for j, cname in enumerate(ind_names):
                blocks.append(Nz * ind[:, [j]])
                names += [f"{cname}*{c}" for c in self.num_cols_]

        return np.hstack(blocks).astype(float), names
