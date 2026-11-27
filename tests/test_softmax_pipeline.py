"""Tes SoftmaxRegression dan opsi v3/v4 RegressionPipeline (dipakai model final v4). Jalankan: python tests/test_softmax_pipeline.py

Hanya data sintetis kecil (tanpa data kompetisi, tanpa scikit-learn), total < 1-2 detik.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.softmax_reg import SoftmaxRegression  # noqa: E402
from src.preprocessing.pipeline_reg import POSITIONS, RegressionPipeline  # noqa: E402

ATTRS = ["umpan_silang", "penyelesaian", "akurasi_sundulan", "umpan_pendek", "tendangan_voli",
         "skill_dribel", "lengkung_bola", "akurasi_tendangan_bebas", "umpan_panjang", "kontrol_bola",
         "akselerasi", "kecepatan_sprint", "kelincahan", "reaksi", "keseimbangan", "kekuatan_tembakan",
         "lompatan", "stamina", "kekuatan", "tembakan_jarak_jauh", "agresivitas", "intersepsi",
         "posisi_mental", "visi", "penalti", "ketenangan", "kesadaran_menjaga", "tekel_berdiri",
         "tekel_meluncur", "kiper_menyelam", "kiper_menangkap", "kiper_menendang", "kiper_posisi",
         "kiper_refleks"]


# ---------------------------------------------------------------------------- SoftmaxRegression
def test_softmax_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), rng.integers(0, 4, size=40)
    m = SoftmaxRegression(lambda_=0.1)
    Y = np.eye(4)[y]
    W, b = rng.normal(size=(3, 4)), rng.normal(size=4)
    _, gW, gb = m._loss_grad(X, Y, W, b)
    eps = 1e-6
    for i, j in [(0, 0), (2, 3), (1, 1)]:
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        num = (m._loss_grad(X, Y, Wp, b)[0] - m._loss_grad(X, Y, Wm, b)[0]) / (2 * eps)
        assert abs(num - gW[i, j]) < 1e-6
    bp, bm = b.copy(), b.copy()
    bp[2] += eps
    bm[2] -= eps
    assert abs((m._loss_grad(X, Y, W, bp)[0] - m._loss_grad(X, Y, W, bm)[0]) / (2 * eps) - gb[2]) < 1e-6


def test_softmax_learns_blobs_and_proba_sums_to_one():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [4, 0], [0, 4]])
    labels = np.array(["c", "a", "b"], dtype=object)
    k = rng.integers(0, 3, size=300)
    X = centers[k] + 0.7 * rng.normal(size=(300, 2))
    m = SoftmaxRegression(lambda_=1e-3, epochs=2000).fit(X, labels[k])
    assert list(m.classes_) == ["a", "b", "c"]
    P = m.predict_proba(X)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.mean(m.predict(X) == labels[k]) > 0.95
    assert m.loss_history_[-1] < m.loss_history_[0]


# ---------------------------------------------------------------------------- pipeline (data sintetis)
def make_df(n=360, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.array(POSITIONS, dtype=object)[np.arange(n) % len(POSITIONS)]
    df = pd.DataFrame({"id": [f"r{i}" for i in range(n)]})
    df["potensi"] = rng.integers(55, 90, n)
    df["usia"] = rng.integers(16, 40, n)
    overall = rng.normal(66, 6, n)
    df["nilai_pasar"] = np.exp(0.15 * overall + 0.05 * (df["potensi"] - overall) + rng.normal(0, 0.1, n) + 3)
    df["gaji"] = (df["nilai_pasar"] / 200).round()
    df["tinggi_cm"] = rng.normal(181, 6, n)
    df["berat_kg"] = rng.normal(75, 6, n)
    df["level_liga"] = rng.integers(1, 5, n) + rng.normal(0, 0.1, n)
    df["kaki_lemah"] = rng.integers(1, 6, n)
    df["gerakan_skill"] = rng.integers(1, 6, n)
    df["reputasi_internasional"] = rng.integers(1, 4, n)
    df["klausul_pelepasan"] = df["nilai_pasar"] * np.exp(rng.normal(0.6, 0.05, n))
    shift = {p: rng.normal(0, 8, len(ATTRS)) for p in POSITIONS}
    A = np.array([shift[p] for p in pos]) + overall[:, None] - 10 + rng.normal(0, 4, (n, len(ATTRS)))
    for j, c in enumerate(ATTRS):
        df[c] = np.clip(A[:, j], 5, 95)
    gk = pos == "Kiper"
    for c in ATTRS[-5:]:
        df.loc[gk, c] = df.loc[gk, c] + 40
        df.loc[~gk, c] = 12
    df["posisi_utama"] = pos
    df["kaki_dominan"] = np.where(rng.random(n) < 0.75, "Kanan", "Kiri")
    df["tipe_badan"] = np.where(rng.random(n) < 0.5, "Normal (170-185)", "Lean (170-185)")
    df["target"] = np.round(overall)
    # Pola null seperti data asli.
    df.loc[rng.random(n) < 0.1, "nilai_pasar"] = np.nan
    df.loc[rng.random(n) < 0.03, "nilai_pasar"] = 0.0
    df.loc[rng.random(n) < 0.1, "klausul_pelepasan"] = np.nan
    df.loc[rng.random(n) < 0.05, "posisi_utama"] = np.nan
    df.loc[rng.random(n) < 0.03, "akselerasi"] = np.nan
    return df


def test_lv_uses_raw_money_not_log1p():
    """Regresi bug v2: lv harus log(nilai_pasar), bukan log(log1p(nilai_pasar))."""
    df = make_df()
    p = RegressionPipeline(value_features=True, position_interactions=True).fit(df)
    lv, _ = p._lv(df, p._clean(df))
    ok = (df["nilai_pasar"] > 0).to_numpy()
    assert np.allclose(lv[ok], np.log(df.loc[ok, "nilai_pasar"].to_numpy()))
    assert 0.4 < p.lv_offset_ < 0.8  # offset sintetis 0.6 di skala log


def test_v3_options_build_and_membership():
    df = make_df()
    tr, te = df.iloc[:300], df.iloc[300:].drop(columns="target")
    p = RegressionPipeline(value_features=True, position_interactions=True, pos_imputer="softmax",
                           pos_sigma=1.0, klausul_impute="regresi").fit(tr)
    X, names = p.transform(te, soft_position=True)
    assert X.shape == (len(te), len(names)) and np.isfinite(X).all()
    for s in (None, 0.6, 1.2):
        M = p.position_membership(te, soft=True, sigma=s)
        assert np.allclose(M.sum(axis=1), 1.0)
        known = te["posisi_utama"].notna().to_numpy()
        assert set(np.unique(M[known])) <= {0.0, 1.0}  # posisi diketahui tetap one-hot
    W = p.position_weights(te, 1.0)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert set(p.guess_positions(te)) <= set(POSITIONS)
    # Mode lama tidak terpengaruh opsi baru.
    X0, _ = RegressionPipeline().fit(tr).transform(te)
    assert np.isfinite(X0).all()


def test_v4_options_build():
    df = make_df(seed=3)
    df.loc[df.index[:40:3], "nilai_pasar"] = np.nan
    df.loc[df.index[:40:3], "klausul_pelepasan"] = np.nan  # sebagian baris nilai+klausul null
    tr, te = df.iloc[:300], df.iloc[300:].drop(columns="target")
    kw = dict(value_features=True, position_interactions=True, pos_imputer="softmax", pos_sigma=1.0,
              klausul_impute="regresi", attr_impute="regresi", lv_impute_gaji=True, rep_onehot=True)
    for vp in ("kelompok", "posisi"):
        p = RegressionPipeline(**kw, value_pos=vp).fit(tr)
        X, names = p.transform(te, soft_position=True)
        assert X.shape == (len(te), len(names)) and np.isfinite(X).all()
        assert any(n.startswith(f"{vp}=") for n in names) and any(n.startswith("reputasi=") for n in names)
    # Imputasi atribut regresi: nilai akselerasi yang null tidak lagi sama dengan median.
    d = p._clean(tr)
    N = p._impute_numeric(d[p.impute_cols_].astype(float), p.impute_positions(tr), d)
    miss = tr["akselerasi"].isna().to_numpy()
    assert miss.any() and N["akselerasi"].notna().all()
    assert not np.allclose(N.loc[miss, "akselerasi"], p.num_median_["akselerasi"])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("OK", t.__name__)
    print(f"{len(tests)} tes lolos")
