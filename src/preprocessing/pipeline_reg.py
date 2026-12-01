"""Pipeline preprocessing dataset regresi (rating pemain).

fit() hanya di data train; transform() untuk train, validasi, dan test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.linreg import LinearRegression
from ..models.softmax_reg import SoftmaxRegression

GROUP_MAP = {
    "Kiper": "Kiper",
    "Bek Kanan": "Bek", "Bek Kiri": "Bek", "Bek Tengah": "Bek",
    "Gelandang Bertahan": "Gelandang", "Gelandang Kanan": "Gelandang", "Gelandang Kiri": "Gelandang",
    "Gelandang Serang": "Gelandang", "Gelandang Tengah": "Gelandang",
    "Penyerang Sayap Kanan": "Penyerang", "Penyerang Sayap Kiri": "Penyerang",
    "Penyerang Tengah": "Penyerang",
}
MONEY_COLS = ["nilai_pasar", "gaji", "klausul_pelepasan"]
ZERO_FLAG_COLS = ["nilai_pasar", "gaji"]
NON_SKILL_COLS = {"potensi", "usia", "tinggi_cm", "berat_kg", "level_liga",
                  "reputasi_internasional", *MONEY_COLS}
DROP_COLS = {"id", "target"}
KIPER_THRESHOLD = 40.0
POSITIONS = sorted(GROUP_MAP)
NON_ATTR_SKILL = {"kaki_lemah", "gerakan_skill"}
AGES = list(range(17, 37))
VALUE_DROP = ("nilai_pasar", "klausul_pelepasan", "nilai_pasar_nol", "gaji", "gaji_nol", "level_liga")


class RegressionPipeline:
    """Preprocessing dataset rating pemain menjadi matriks NumPy.

    Parameters
    ----------
    num_impute : "median" | "median_posisi"
    body_na : "kategori" | "modus"
    cat_position : "posisi" | "kelompok"   one-hot efek utama posisi.
    interaction : None | "posisi" | "kelompok"   atribut x indikator kategori (butuh L2).
    min_abs_corr : float | None   buang fitur dengan |korelasi| dengan target di bawah nilai ini.
    value_features : bool   basis nilai pasar: polinom lv = log(nilai_pasar) dan potensi, per usia.
    position_interactions : bool   m_p dan m_p x atribut/100 untuk 12 posisi.
    drop_features : list | None   default VALUE_DROP jika value_features aktif.
    pos_imputer : "centroid" | "softmax"   imputasi posisi_utama.
    pos_lambda : float   L2 softmax posisi.
    pos_sigma : float | None   bobot posisi baris null:
        w_p ∝ P(p) * exp(-0.5 * ((pred_attr_p - pred_value) / sigma)^2)
    klausul_impute : "offset" | "regresi"   cara mengisi lv dari klausul_pelepasan.
    attr_impute : "median" | "regresi"   imputasi atribut skill.
    lv_impute_gaji : bool   pakai gaji saat nilai_pasar dan klausul sama-sama null.
    rep_onehot : bool   one-hot reputasi_internasional.
    value_pos : None | "kelompok" | "posisi"   basis nilai pasar x keanggotaan posisi.
    """

    def __init__(self, num_impute: str = "median", body_na: str = "kategori",
                 cat_position: str = "posisi", interaction: str | None = None,
                 min_abs_corr: float | None = None, value_features: bool = False,
                 position_interactions: bool = False, drop_features: list[str] | None = None,
                 pos_imputer: str = "centroid", pos_lambda: float = 1e-3,
                 pos_sigma: float | None = None, klausul_impute: str = "offset",
                 attr_impute: str = "median", lv_impute_gaji: bool = False, rep_onehot: bool = False,
                 value_pos: str | None = None):
        assert pos_imputer in ("centroid", "softmax")
        assert klausul_impute in ("offset", "regresi")
        assert attr_impute in ("median", "regresi")
        assert value_pos in (None, "kelompok", "posisi")
        assert pos_sigma is None or (value_features and position_interactions), \
            "pos_sigma butuh value_features=True dan position_interactions=True."
        assert value_pos is None or (value_features and position_interactions), \
            "value_pos butuh value_features=True dan position_interactions=True."
        self.pos_imputer = pos_imputer
        self.pos_lambda = pos_lambda
        self.pos_sigma = pos_sigma
        self.klausul_impute = klausul_impute
        self.attr_impute = attr_impute
        self.lv_impute_gaji = lv_impute_gaji
        self.rep_onehot = rep_onehot
        self.value_pos = value_pos
        assert num_impute in ("median", "median_posisi")
        assert body_na in ("kategori", "modus")
        assert cat_position in ("posisi", "kelompok")
        assert interaction in (None, "posisi", "kelompok")
        assert not (position_interactions and interaction is not None), \
            "position_interactions menggantikan interaction; pilih salah satu."
        self.num_impute = num_impute
        self.body_na = body_na
        self.cat_position = cat_position
        self.interaction = interaction
        self.min_abs_corr = min_abs_corr
        self.value_features = value_features
        self.position_interactions = position_interactions
        self.drop_features = drop_features

    def get_params(self) -> dict:
        return {"num_impute": self.num_impute, "body_na": self.body_na,
                "cat_position": self.cat_position, "interaction": self.interaction,
                "min_abs_corr": self.min_abs_corr, "value_features": self.value_features,
                "position_interactions": self.position_interactions,
                "drop_features": self.drop_features, "pos_imputer": self.pos_imputer,
                "pos_lambda": self.pos_lambda, "pos_sigma": self.pos_sigma,
                "klausul_impute": self.klausul_impute, "attr_impute": self.attr_impute,
                "lv_impute_gaji": self.lv_impute_gaji, "rep_onehot": self.rep_onehot,
                "value_pos": self.value_pos}

    @property
    def _standardize_all(self) -> bool:
        return self.value_features or self.position_interactions

    # ------------------------------------------------------------------ langkah 1: pembersihan
    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["level_liga"] = out["level_liga"].round()
        out["bentuk_badan"] = out["tipe_badan"].str.extract(r"^(\w+)", expand=False)
        for c in ZERO_FLAG_COLS:
            out[f"{c}_nol"] = (out[c] == 0).astype(float)
        for c in MONEY_COLS:
            out[c] = np.log1p(out[c])
        return out

    # ------------------------------------------------------------------ langkah 2: posisi
    def _guess_positions(self, df: pd.DataFrame) -> np.ndarray:
        S = df[self.skill_cols_].astype(float).fillna(self.skill_median_)
        is_gk = S[self.kiper_cols_].mean(axis=1).to_numpy() > KIPER_THRESHOLD
        Z = ((S - self.skill_mean_) / self.skill_std_).to_numpy()
        dist = ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        guess = self.centroid_labels_[dist.argmin(axis=1)]
        return np.where(is_gk, "Kiper", guess).astype(object)

    def _sq_dist(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        S = d[self.skill_cols_].astype(float).fillna(self.skill_median_)
        is_gk = S[self.kiper_cols_].mean(axis=1).to_numpy() > KIPER_THRESHOLD
        Z = ((S - self.skill_mean_) / self.skill_std_).to_numpy()
        return ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2), is_gk

    def _proba_from_dist(self, dist: np.ndarray, is_gk: np.ndarray, temp: float) -> np.ndarray:
        logit = -dist / (2.0 * temp)
        logit -= logit.max(axis=1, keepdims=True)
        p = np.exp(logit)
        p /= p.sum(axis=1, keepdims=True)
        out = np.zeros((len(dist), len(POSITIONS)))
        for j, lab in enumerate(self.centroid_labels_):
            out[:, POSITIONS.index(lab)] = p[:, j]
        out[is_gk] = 0.0
        out[is_gk, POSITIONS.index("Kiper")] = 1.0
        return out

    def position_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilitas posisi (n, 12), kolom = POSITIONS."""
        d = self._clean(df)
        if self.pos_imputer == "softmax":
            P = self.pos_model_.predict_proba(self._pos_feature_matrix(d))
            out = np.zeros((len(d), len(POSITIONS)))
            for k, lab in enumerate(self.pos_model_.classes_):
                out[:, POSITIONS.index(lab)] = P[:, k]
            return out
        dist, is_gk = self._sq_dist(d)
        return self._proba_from_dist(dist, is_gk, self.pos_temp_)

    def _pos_feature_matrix(self, d: pd.DataFrame) -> np.ndarray:
        S = d[self.skill_cols_].astype(float).fillna(self.skill_median_)
        Z = ((S - self.skill_mean_) / self.skill_std_).to_numpy()
        hb = d[["tinggi_cm", "berat_kg"]].astype(float).fillna(self.hb_median_)
        hbz = ((hb - self.hb_mean_) / self.hb_std_).to_numpy()
        kaki = d["kaki_dominan"].fillna(self.pos_kaki_mode_).to_numpy(dtype=object)
        K = np.column_stack([(kaki == c).astype(float) for c in self.pos_kaki_cats_[1:]]) \
            if len(self.pos_kaki_cats_) > 1 else np.empty((len(d), 0))
        return np.hstack([Z, hbz, K])

    def _fit_pos_softmax(self, d: pd.DataFrame) -> None:
        hb = d[["tinggi_cm", "berat_kg"]].astype(float)
        self.hb_median_ = hb.median()
        hb = hb.fillna(self.hb_median_)
        self.hb_mean_, self.hb_std_ = hb.mean(), hb.std().replace(0, 1.0)
        self.pos_kaki_mode_ = d["kaki_dominan"].mode().iloc[0]
        self.pos_kaki_cats_ = sorted(d["kaki_dominan"].dropna().unique())
        known = d["posisi_utama"].notna().to_numpy()
        F = self._pos_feature_matrix(d.loc[known])
        self.pos_model_ = SoftmaxRegression(lambda_=self.pos_lambda).fit(F, d.loc[known, "posisi_utama"].to_numpy())

    # ------------------------------------------------------------------ bobot posisi
    def _fit_pos_weighting(self, df: pd.DataFrame, d: pd.DataFrame, y: np.ndarray) -> None:
        known = d["posisi_utama"].notna().to_numpy()
        Za = self._attr_z(d)
        self.attr_models_ = {}
        for p in POSITIONS:
            m = known & (d["posisi_utama"].to_numpy(dtype=object) == p)
            self.attr_models_[p] = LinearRegression(solver="normal", penalty="l2", lambda_=1e-6).fit(Za[m], y[m])
        V, _ = self._value_block(df, d)
        self.vb_mean_ = V.mean(axis=0)
        sd = V.std(axis=0)
        self.vb_std_ = np.where(sd > 0, sd, 1.0)
        self.value_model_ = LinearRegression(solver="normal", penalty="l2", lambda_=1e-6).fit(
            (V - self.vb_mean_) / self.vb_std_, y)

    def _attr_z(self, d: pd.DataFrame) -> np.ndarray:
        S = d[self.attr_cols_].astype(float).fillna(self.skill_median_[self.attr_cols_])
        return ((S - self.skill_mean_[self.attr_cols_]) / self.skill_std_[self.attr_cols_]).to_numpy()

    def position_weights(self, df: pd.DataFrame, sigma: float) -> np.ndarray:
        if not hasattr(self, "value_model_"):
            raise RuntimeError("Bobot sigma butuh value_features + position_interactions + target saat fit().")
        d = self._clean(df)
        P = self.position_proba(df)
        pa = np.column_stack([self.attr_models_[p].predict(self._attr_z(d)) for p in POSITIONS])
        V, _ = self._value_block(df, d)
        pv = self.value_model_.predict((V - self.vb_mean_) / self.vb_std_)
        logw = np.log(np.maximum(P, 1e-300)) - 0.5 * ((pa - pv[:, None]) / sigma) ** 2
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=1, keepdims=True)

    def _fit_pos_temperature(self, d: pd.DataFrame) -> float:
        known = (d["posisi_utama"].notna() & (d["posisi_utama"] != "Kiper")).to_numpy()
        dist, _ = self._sq_dist(d.loc[known])
        truth = d.loc[known, "posisi_utama"].map(POSITIONS.index).to_numpy()
        no_gk = np.zeros(len(dist), dtype=bool)
        best = (np.inf, 1.0)
        for t in np.logspace(-1, 2, 61):
            p = self._proba_from_dist(dist, no_gk, t)[np.arange(len(truth)), truth]
            best = min(best, (float(-np.mean(np.log(np.maximum(p, 1e-300)))), float(t)))
        return best[1]

    def position_membership(self, df: pd.DataFrame, soft: bool = False,
                            sigma: float | None = None) -> np.ndarray:
        """Keanggotaan posisi (n, 12): one-hot untuk posisi diketahui, bobot posisi untuk null (soft)."""
        pos = self.impute_positions(df)
        M = np.column_stack([(pos == p).astype(float) for p in POSITIONS])
        null = pd.isna(df["posisi_utama"]).to_numpy()
        if soft and null.any():
            s = self.pos_sigma if sigma is None else sigma
            sub = df.loc[null]
            M[null] = self.position_proba(sub) if s is None else self.position_weights(sub, s)
        return M

    def guess_positions(self, df: pd.DataFrame) -> np.ndarray:
        if self.pos_imputer == "softmax":
            return np.array(POSITIONS, dtype=object)[self.position_proba(df).argmax(axis=1)]
        return self._guess_positions(self._clean(df))

    def impute_positions(self, df: pd.DataFrame) -> np.ndarray:
        pos = df["posisi_utama"].to_numpy(dtype=object)
        null = pd.isna(df["posisi_utama"]).to_numpy()
        if null.any():
            pos = pos.copy()
            pos[null] = self.guess_positions(df.loc[null])
        return pos

    # ------------------------------------------------------------------ fit / transform
    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None) -> "RegressionPipeline":
        d = self._clean(df)
        num_cols = [c for c in df.select_dtypes("number").columns if c not in DROP_COLS]
        drop = self.drop_features if self.drop_features is not None else (VALUE_DROP if self.value_features else ())
        self.drop_ = set(drop)
        all_num = [c for c in num_cols if c != "level_liga"] + [f"{c}_nol" for c in ZERO_FLAG_COLS]
        self.skill_cols_ = [c for c in num_cols if c not in NON_SKILL_COLS]
        self.kiper_cols_ = [c for c in self.skill_cols_ if c.startswith("kiper_")]
        self.attr_cols_ = [c for c in self.skill_cols_ if c not in NON_ATTR_SKILL]
        self.num_cols_ = [c for c in all_num if c not in self.drop_]
        self.impute_cols_ = self.num_cols_ + [c for c in self.attr_cols_ if c not in self.num_cols_]

        S = d[self.skill_cols_].astype(float)
        self.skill_median_ = S.median()
        S = S.fillna(self.skill_median_)
        self.skill_mean_, self.skill_std_ = S.mean(), S.std().replace(0, 1.0)
        Z = (S - self.skill_mean_) / self.skill_std_
        known = d["posisi_utama"].notna() & (d["posisi_utama"] != "Kiper")
        cent = Z[known].groupby(d.loc[known, "posisi_utama"]).mean()
        self.centroid_labels_ = cent.index.to_numpy(dtype=object)
        self.centroids_ = cent.to_numpy()
        if self.pos_imputer == "softmax":
            self._fit_pos_softmax(d)

        pos = self.impute_positions(df)
        if self.position_interactions and self.pos_imputer == "centroid":
            self.pos_temp_ = self._fit_pos_temperature(d)

        if self.attr_impute == "regresi":
            self._fit_attr_imputer(d, pos)

        N = d[self.impute_cols_].astype(float)
        self.num_median_ = N.median()
        if self.num_impute == "median_posisi":
            self.num_median_pos_ = N.groupby(pos).median()

        cat = self._cat_position_values(pos)
        bentuk = self._fill_body(d["bentuk_badan"], fit=True)
        self.categories_ = {
            "pos": sorted(pd.unique(cat)),
            "kaki_dominan": sorted(d["kaki_dominan"].dropna().unique()),
            "bentuk_badan": sorted(bentuk.unique()),
            "level_liga": sorted(d["level_liga"].dropna().unique()),
            "reputasi": sorted(d["reputasi_internasional"].dropna().unique()),
        }
        self.kaki_mode_ = d["kaki_dominan"].mode().iloc[0]
        self.level_median_ = float(d["level_liga"].median())
        self.rep_median_ = float(d["reputasi_internasional"].median())

        N = self._impute_numeric(N, pos, d)
        self.num_mean_, self.num_std_ = N.mean(), N.std().replace(0, 1.0)

        y_fit = None
        if y is not None:
            y_fit = np.asarray(y, dtype=float)
        elif "target" in df.columns:
            y_fit = df["target"].to_numpy(dtype=float)

        if self.value_features:
            self._fit_value(df, d)
            if self.position_interactions and y_fit is not None:
                self._fit_pos_weighting(df, d, y_fit)
            elif self.pos_sigma is not None:
                raise ValueError("pos_sigma butuh target: berikan y atau kolom 'target' saat fit().")

        self.keep_ = None
        self.col_mean_ = self.col_std_ = None
        X, names = self._build(df)
        if self._standardize_all:
            self.col_mean_ = X.mean(axis=0)
            std = X.std(axis=0)
            self.col_std_ = np.where(std > 0, std, 1.0)
            X = (X - self.col_mean_) / self.col_std_
        if self.min_abs_corr is not None:
            y = y_fit
            Xc, yc = X - X.mean(axis=0), y - y.mean()
            denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
            corr = np.divide(Xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0)
            self.keep_ = np.abs(corr) >= self.min_abs_corr
            names = [n for n, k in zip(names, self.keep_) if k]
        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame, soft_position: bool = False,
                  sigma: float | None = None) -> tuple[np.ndarray, list[str]]:
        X, names = self._build(df, soft_position, sigma)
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

    def _attr_imp_features(self, S: pd.DataFrame, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = ((S.fillna(self.skill_median_) - self.skill_mean_) / self.skill_std_).to_numpy()
        Pm = np.column_stack([(pos == p).astype(float) for p in POSITIONS])
        return Z, Pm

    def _fit_attr_imputer(self, d: pd.DataFrame, pos: np.ndarray) -> None:
        """Satu regresi per atribut skill: atribut ~ atribut lain + one-hot posisi."""
        S = d[self.skill_cols_].astype(float)
        Z, Pm = self._attr_imp_features(S, pos)
        self.attr_imp_ = {}
        for j, c in enumerate(self.skill_cols_):
            obs = S[c].notna().to_numpy()
            F = np.hstack([np.delete(Z, j, axis=1), Pm])
            self.attr_imp_[c] = LinearRegression(solver="normal", penalty="l2", lambda_=1e-6).fit(
                F[obs], S[c].to_numpy()[obs])

    def _impute_attr_regression(self, N: pd.DataFrame, pos: np.ndarray, d: pd.DataFrame) -> pd.DataFrame:
        S = d[self.skill_cols_].astype(float)
        if not S.isna().any().any():
            return N
        N = N.copy()
        Z, Pm = self._attr_imp_features(S, pos)
        for j, c in enumerate(self.skill_cols_):
            miss = S[c].isna().to_numpy()
            if miss.any() and c in N.columns:
                F = np.hstack([np.delete(Z[miss], j, axis=1), Pm[miss]])
                N.loc[miss, c] = np.clip(self.attr_imp_[c].predict(F), 1.0, 99.0)
        return N

    def _impute_numeric(self, N: pd.DataFrame, pos: np.ndarray, d: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.attr_impute == "regresi" and d is not None:
            N = self._impute_attr_regression(N, pos, d)
        if self.num_impute == "median_posisi":
            per_row = self.num_median_pos_.reindex(pos).set_axis(N.index)
            N = N.fillna(per_row)
        return N.fillna(self.num_median_)

    # ------------------------------------------------------------------ basis nilai pasar
    # Fungsi uang membaca df mentah (d hasil _clean sudah log1p).
    @staticmethod
    def _log_money(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        nv = df["nilai_pasar"].to_numpy(dtype=float)
        kl = df["klausul_pelepasan"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.where(nv > 0, np.log(np.where(nv > 0, nv, 1.0)), np.nan),
                    np.where(kl > 0, np.log(np.where(kl > 0, kl, 1.0)), np.nan))

    def _lv_impute_matrix(self, d: pd.DataFrame) -> np.ndarray:
        S = d[self.skill_cols_].astype(float).fillna(self.skill_median_)
        Z = ((S - self.skill_mean_) / self.skill_std_).to_numpy()
        up = (d[["usia", "potensi"]].to_numpy(dtype=float) - self.up_mean_) / self.up_std_
        if not self.lv_impute_gaji:
            return np.hstack([Z, up])
        G = (self._gaji_raw(d) - self.gj_mean_) / self.gj_std_
        return np.hstack([Z, up, G])

    def _gaji_raw(self, d: pd.DataFrame) -> np.ndarray:
        lg = d["gaji"].to_numpy(dtype=float)
        tier = np.clip(d["level_liga"].to_numpy(dtype=float), 1, 4)
        tier = np.where(np.isnan(tier), self.tier_median_, tier)
        cols = [lg, lg ** 2, d["gaji_nol"].to_numpy(dtype=float)]
        for t in (2, 3, 4):
            m = (tier == t).astype(float)
            cols += [m, m * lg]
        return np.column_stack(cols)

    def _klausul_raw(self, df: pd.DataFrame, lkl: np.ndarray) -> np.ndarray:
        lg = np.log1p(df["gaji"].to_numpy(dtype=float))
        u = df["usia"].to_numpy(dtype=float)
        p = df["potensi"].to_numpy(dtype=float)
        tier = np.clip(df["level_liga"].round().to_numpy(dtype=float), 1, 4)
        tier = np.where(np.isnan(tier), self.tier_median_, tier)
        cols = [lkl, lkl ** 2, lg, lg ** 2, lkl * lg, u, u ** 2, p, p ** 2, lkl * u, lkl * p, u * p]
        for t in (1, 2, 3, 4):
            m = (tier == t).astype(float)
            cols += [m, m * lkl, m * lg]
        return np.column_stack(cols)

    def _lv_from_klausul(self, df: pd.DataFrame, lkl: np.ndarray) -> np.ndarray:
        if self.klausul_impute == "offset":
            return lkl - self.lv_offset_
        F = (self._klausul_raw(df, lkl) - self.kl_mean_) / self.kl_std_
        out = np.full(len(lkl), np.nan)
        ok = ~np.isnan(lkl)
        if ok.any():
            out[ok] = self.kl_model_.predict(F[ok])
        return out

    def _lv(self, df: pd.DataFrame, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lnv, lkl = self._log_money(df)
        lv = lnv.copy()
        fill = np.isnan(lnv) & ~np.isnan(lkl)
        if fill.any():
            lv[fill] = self._lv_from_klausul(df.loc[fill], lkl[fill])
        null = np.isnan(lv)
        if null.any():
            lv[null] = self.lv_imputer_.predict(self._lv_impute_matrix(d.loc[null]))
        return lv, null.astype(float)

    def _fit_value(self, df: pd.DataFrame, d: pd.DataFrame) -> None:
        lnv, lkl = self._log_money(df)
        both = ~np.isnan(lnv) & ~np.isnan(lkl)
        self.lv_offset_ = float(np.median(lkl[both] - lnv[both]))
        self.tier_median_ = float(np.clip(df["level_liga"].round(), 1, 4).median())
        if self.lv_impute_gaji:
            G = self._gaji_raw(d)
            self.gj_mean_ = G.mean(axis=0)
            sd = G.std(axis=0)
            self.gj_std_ = np.where(sd > 0, sd, 1.0)
        if self.klausul_impute == "regresi":
            F = self._klausul_raw(df.loc[both], lkl[both])
            self.kl_mean_ = F.mean(axis=0)
            sd = F.std(axis=0)
            self.kl_std_ = np.where(sd > 0, sd, 1.0)
            self.kl_model_ = LinearRegression(solver="normal", penalty="l2", lambda_=1e-6).fit(
                (F - self.kl_mean_) / self.kl_std_, lnv[both])
        lv = lnv.copy()
        fill = np.isnan(lnv) & ~np.isnan(lkl)
        lv[fill] = self._lv_from_klausul(df.loc[fill], lkl[fill])
        up = d[["usia", "potensi"]].to_numpy(dtype=float)
        self.up_mean_, self.up_std_ = up.mean(axis=0), up.std(axis=0)
        ok = ~np.isnan(lv)
        F = self._lv_impute_matrix(d)
        self.lv_imputer_ = LinearRegression(solver="normal", penalty="l2", lambda_=1e-6).fit(F[ok], lv[ok])
        lv, _ = self._lv(df, d)
        # Dipusatkan agar polinom lv kurang kolinear.
        self.lv_center_ = float(lv.mean())
        self.pot_center_ = float((d["potensi"].to_numpy(dtype=float) / 100).mean())

    def _value_core(self, df: pd.DataFrame, d: pd.DataFrame):
        lv, lv_null = self._lv(df, d)
        return lv - self.lv_center_, d["potensi"].to_numpy(dtype=float) / 100 - self.pot_center_, lv_null

    def _value_block(self, df: pd.DataFrame, d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        L, P, lv_null = self._value_core(df, d)
        cols = [L, L ** 2, L ** 3, P, P ** 2, L * P, P * L ** 2, lv_null]
        names = ["lv", "lv^2", "lv^3", "pot", "pot^2", "lv*pot", "pot*lv^2", "lv_null"]
        age = np.clip(d["usia"].to_numpy(dtype=float), AGES[0], AGES[-1])
        for a in AGES:
            m = (age == a).astype(float)
            cols += [m, m * L, m * L ** 2, m * P, m * L * P]
            names += [f"usia={a}", f"usia={a}*lv", f"usia={a}*lv^2", f"usia={a}*pot", f"usia={a}*lv*pot"]
        return np.column_stack(cols), names

    @staticmethod
    def _one_hot(values: np.ndarray, categories: list, prefix: str, drop_first: bool):
        cats = categories[1:] if drop_first else categories
        M = np.column_stack([(values == c).astype(float) for c in cats]) if cats else np.empty((len(values), 0))
        return M, [f"{prefix}={c}" for c in cats]

    def _build(self, df: pd.DataFrame, soft_position: bool = False,
               sigma: float | None = None) -> tuple[np.ndarray, list[str]]:
        d = self._clean(df)
        pos = self.impute_positions(df)

        N = self._impute_numeric(d[self.impute_cols_].astype(float), pos, d)
        Nz = ((N[self.num_cols_] - self.num_mean_[self.num_cols_]) / self.num_std_[self.num_cols_]).to_numpy()
        blocks, names = [Nz], list(self.num_cols_)

        blocks.append(pd.isna(df["posisi_utama"]).to_numpy(dtype=float)[:, None])
        names.append("posisi_null")

        cat = self._cat_position_values(pos)
        kaki = d["kaki_dominan"].fillna(self.kaki_mode_).to_numpy(dtype=object)
        bentuk = self._fill_body(d["bentuk_badan"]).to_numpy(dtype=object)
        level = d["level_liga"].fillna(self.level_median_).to_numpy()
        one_hots = [(kaki, "kaki_dominan", "kaki_dominan"), (bentuk, "bentuk_badan", "bentuk_badan")]
        if not self.position_interactions:
            one_hots.insert(0, (cat, "pos", self.cat_position))
        if "level_liga" not in self.drop_:
            one_hots.append((level, "level_liga", "level_liga"))
        if self.rep_onehot:
            rep = d["reputasi_internasional"].fillna(self.rep_median_).to_numpy()
            one_hots.append((rep, "reputasi", "reputasi"))
        for values, key, prefix in one_hots:
            M, n = self._one_hot(values, self.categories_[key], prefix, drop_first=True)
            blocks.append(M)
            names += n

        if self.value_features:
            V, n = self._value_block(df, d)
            blocks.append(V)
            names += n

        if self.position_interactions:
            Mp = self.position_membership(df, soft=soft_position, sigma=sigma)
            A = N[self.attr_cols_].to_numpy() / 100.0
            blocks.append(Mp)
            names += [f"posisi={p}" for p in POSITIONS]
            for j, p in enumerate(POSITIONS):
                blocks.append(A * Mp[:, [j]])
                names += [f"posisi={p}*{c}" for c in self.attr_cols_]

            if self.value_pos is not None:
                L, P, _ = self._value_core(df, d)
                if self.value_pos == "posisi":
                    G, labels = Mp, POSITIONS
                else:
                    labels = sorted(set(GROUP_MAP.values()))
                    G = np.column_stack([Mp[:, [GROUP_MAP[p] == g for p in POSITIONS]].sum(axis=1) for g in labels])
                for j, g in enumerate(labels):
                    m = G[:, j]
                    blocks.append(np.column_stack([m * L, m * L ** 2, m * P, m * L * P]))
                    names += [f"{self.value_pos}={g}*{t}" for t in ("lv", "lv^2", "pot", "lv*pot")]

        if self.interaction is not None:
            inter_vals = np.array([GROUP_MAP[p] for p in pos], dtype=object) if self.interaction == "kelompok" else pos
            inter_cats = sorted(set(GROUP_MAP.values())) if self.interaction == "kelompok" else sorted(GROUP_MAP)
            ind, ind_names = self._one_hot(inter_vals, inter_cats, self.interaction, drop_first=False)
            for j, cname in enumerate(ind_names):
                blocks.append(Nz * ind[:, [j]])
                names += [f"{cname}*{c}" for c in self.num_cols_]

        X = np.hstack(blocks).astype(float)
        if self.col_mean_ is not None:
            X = (X - self.col_mean_) / self.col_std_
        return X, names
