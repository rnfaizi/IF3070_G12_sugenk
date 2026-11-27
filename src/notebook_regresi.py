# %% [markdown]
# # Regresi Rating Pemain: Linear Regression From Scratch
#
# Kelompok 12 "sugenk". Pemilik: E (Muhammad Ghiffary Alfathan).
#
# 1. Model from scratch (OLS, L2, L1) vs scikit-learn pada split 80/20.
# 2. Perbandingan struktur model dengan 5-fold CV.
# 3. Tuning gradient descent, L1, dan post-processing.
# 4. Model v4 (model final): basis nilai pasar + interaksi posisi.
# 5. Retrain di seluruh train, submisi, dan verifikasi GD.
#
# Pipeline selalu di-fit di data train (di CV: per fold train). Semua randomness memakai `SEED`.

# %%
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import matplotlib.pyplot as plt  # noqa: E402

if not IN_NOTEBOOK:
    plt.show = lambda *args, **kwargs: plt.close("all")


def show(obj, title: str = ""):
    if IN_NOTEBOOK:
        from IPython.display import display
        display(obj)
        return
    text = obj.to_string() if hasattr(obj, "to_string") else str(obj)
    print(f"\n=== {title} ===\n{text}\n" if title else f"\n{text}\n")


ROOT = Path.cwd().parent if Path.cwd().name == "src" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, OUTPUT_DIR, SEED  # noqa: E402
from src.models.linreg import LinearRegression  # noqa: E402
from src.preprocessing.pipeline_reg import GROUP_MAP, RegressionPipeline  # noqa: E402
from src.utils.metrics import mae, r2, rmse  # noqa: E402

# scikit-learn hanya sebagai pembanding.
from sklearn.linear_model import Lasso, Ridge  # noqa: E402
from sklearn.linear_model import LinearRegression as SkLinearRegression  # noqa: E402

OUT = OUTPUT_DIR / "regresi"
FIG_DIR, MODEL_DIR, TMP_DIR = OUT / "figures", OUT / "models", OUT / "tmp"
for d in (FIG_DIR, MODEL_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

matplotlib.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

train = pd.read_csv(DATA_DIR / "regresi" / "train.csv")
test = pd.read_csv(DATA_DIR / "regresi" / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "regresi" / "sample_submission.csv")
y_all = train["target"].to_numpy(dtype=float)
BASELINE_RMSE = 6.9676  # RMSE tebak rata-rata
print("train", train.shape, "| test", test.shape, "| sample_submission", sample_sub.shape)

# %% [markdown]
# ## 1. Split validasi 80/20

# %%
def train_val_split(n: int, val_frac: float = 0.2, seed: int = SEED):
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(val_frac * n))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def kfold_indices(n: int, k: int = 5, seed: int = SEED):
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    return [(np.sort(np.concatenate(folds[:i] + folds[i + 1:])), np.sort(folds[i])) for i in range(k)]


idx_tr, idx_va = train_val_split(len(train))
df_tr, df_va = train.iloc[idx_tr], train.iloc[idx_va]
y_tr, y_va = y_all[idx_tr], y_all[idx_va]

pipe = RegressionPipeline().fit(df_tr)
X_tr, feat_names = pipe.transform(df_tr)
X_va, _ = pipe.transform(df_va)
n_tr = len(y_tr)
print(f"train {X_tr.shape} | validasi {X_va.shape} | {len(feat_names)} fitur")

# %% [markdown]
# ### Learning rate dari konstanta Lipschitz
# L = λ_max(XᵀX / n). Batch GD turun monoton untuk lr < 2/L; dipakai lr = 1/L.

# %%
A_tr = np.hstack([np.ones((n_tr, 1)), X_tr])
eig = np.linalg.eigvalsh(A_tr.T @ A_tr / n_tr)
L_tr = float(np.linalg.eigvalsh(X_tr.T @ X_tr / n_tr).max())
print(f"L = {L_tr:.2f}  ->  1/L = {1 / L_tr:.4f}, batas divergen 2/L = {2 / L_tr:.4f}")
print(f"condition number [1, X]ᵀ[1, X] = {eig.max() / eig.min():,.0f}")

# %% [markdown]
# ## 2. From scratch vs scikit-learn
#
# Objektif model kita: $J(w,b) = \frac{1}{2n}\lVert Xw + b - y\rVert^2 + \text{penalti}(w)$.
#
# - **L2** ($\frac{\lambda}{2}\lVert w\rVert^2$): Ridge meminimalkan $\lVert y - Xw - b\rVert^2 + \alpha\lVert w\rVert^2$,
#   jadi **α_Ridge = n · λ**.
# - **L1** ($\lambda\lVert w\rVert_1$): Lasso meminimalkan $\frac{1}{2n}\lVert y - Xw - b\rVert^2 + \alpha\lVert w\rVert_1$,
#   jadi **α_Lasso = λ**.
#
# Intercept tidak diregularisasi di kedua implementasi.

# %%
LAM_L2, LAM_L1 = 0.01, 0.01
alpha_ridge = n_tr * LAM_L2
alpha_lasso = LAM_L1
print(f"n = {n_tr}, λ_L2 = {LAM_L2} -> α_Ridge = {alpha_ridge:g} | λ_L1 = {LAM_L1} -> α_Lasso = {alpha_lasso:g}")

lr_safe = 1.0 / L_tr
models = {
    "Scratch OLS (normal eq.)": LinearRegression(solver="normal"),
    "Scratch OLS (batch GD)": LinearRegression(solver="batch", lr=lr_safe, epochs=3000, tol=1e-10),
    "Scratch OLS (mini-batch GD)": LinearRegression(solver="minibatch", lr=0.005, batch_size=64, epochs=60, tol=None),
    "sklearn LinearRegression": SkLinearRegression(),
    "Scratch L2 (normal eq.)": LinearRegression(solver="normal", penalty="l2", lambda_=LAM_L2),
    "Scratch L2 (batch GD)": LinearRegression(solver="batch", penalty="l2", lambda_=LAM_L2, lr=lr_safe, epochs=3000, tol=1e-10),
    "sklearn Ridge (α = nλ)": Ridge(alpha=alpha_ridge, solver="cholesky"),
    "Scratch L1 proximal (batch GD)": LinearRegression(solver="batch", penalty="l1", l1_method="proximal",
                                                       lambda_=LAM_L1, lr=lr_safe, epochs=6000, tol=1e-12),
    "Scratch L1 subgradien (batch GD)": LinearRegression(solver="batch", penalty="l1", l1_method="subgradient",
                                                         lambda_=LAM_L1, lr=lr_safe, epochs=3000, tol=None),
    "sklearn Lasso (α = λ)": Lasso(alpha=alpha_lasso, tol=1e-12, max_iter=200_000),
}
REF = {"Scratch OLS": "sklearn LinearRegression", "Scratch L2": "sklearn Ridge (α = nλ)",
       "Scratch L1": "sklearn Lasso (α = λ)"}

rows, fitted = [], {}
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    secs = time.perf_counter() - t0
    fitted[name] = model
    p = model.predict(X_va)
    rows.append({"model": name, "MAE": mae(y_va, p), "RMSE": rmse(y_va, p), "R2": r2(y_va, p),
                 "n_bobot_nol": int(np.sum(model.coef_ == 0)), "waktu_s": secs})
for row in rows:
    ref = next((v for k, v in REF.items() if row["model"].startswith(k)), None)
    row["max|Δw| vs sklearn"] = np.abs(fitted[row["model"]].coef_ - fitted[ref].coef_).max() if ref else np.nan
compare_tbl = pd.DataFrame(rows).set_index("model")
show(compare_tbl.round(5), "compare_tbl")

# %% [markdown]
# ### Verifikasi konversi λ ↔ α
# Ridge dibandingkan bobotnya (α = λ sebagai kontrol negatif). Lasso dibandingkan bobot dan nilai objektif J.

# %%
def objective(model, X, y, penalty, lam):
    r = X @ model.coef_ + model.intercept_ - y
    pen = 0.5 * lam * model.coef_ @ model.coef_ if penalty == "l2" else lam * np.abs(model.coef_).sum()
    return 0.5 * r @ r / len(y) + pen


ours_l2, sk_ridge = fitted["Scratch L2 (normal eq.)"], fitted["sklearn Ridge (α = nλ)"]
wrong_ridge = Ridge(alpha=LAM_L2, solver="cholesky").fit(X_tr, y_tr)
ours_l1, sk_lasso = fitted["Scratch L1 proximal (batch GD)"], fitted["sklearn Lasso (α = λ)"]


def verif_row(label, ours, theirs, penalty, lam):
    return {"perbandingan": label, "max|Δw|": np.abs(ours.coef_ - theirs.coef_).max(),
            "|Δb|": abs(ours.intercept_ - theirs.intercept_),
            "ΔJ": objective(ours, X_tr, y_tr, penalty, lam) - objective(theirs, X_tr, y_tr, penalty, lam)}


verif = pd.DataFrame([
    verif_row("L2 normal eq. vs Ridge(α = nλ)", ours_l2, sk_ridge, "l2", LAM_L2),
    verif_row("L2 normal eq. vs Ridge(α = λ) [konversi salah]", ours_l2, wrong_ridge, "l2", LAM_L2),
    verif_row("L1 proximal GD vs Lasso(α = λ)", ours_l1, sk_lasso, "l1", LAM_L1),
])
zero_ours, zero_sk = ours_l1.coef_ == 0, sk_lasso.coef_ == 0
print(f"Bobot nol: proximal = {zero_ours.sum()}, sklearn = {zero_sk.sum()}, "
      f"sama-sama nol = {(zero_ours & zero_sk).sum()}, berbeda = {(zero_ours != zero_sk).sum()}")
show(verif, "verif")

# %% [markdown]
# - OLS dan Ridge (normal equation) identik dengan sklearn.
# - Batch GD dengan lr = 1/L mendekati solusi persis; mini-batch berfluktuasi di sekitar optimum.
# - L1 proximal menghasilkan bobot tepat nol seperti Lasso; subgradien tidak.

# %%
p_va = fitted["Scratch L2 (normal eq.)"].predict(X_va)
res = y_va - p_va
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].scatter(y_va, p_va, s=6, alpha=0.35)
lims = [y_va.min() - 1, y_va.max() + 1]
axes[0].plot(lims, lims, "k--", lw=1, label="y = ŷ")
axes[0].set(xlabel="target asli", ylabel="prediksi", title=f"Global L2: predicted vs actual (RMSE {rmse(y_va, p_va):.3f})")
axes[0].legend()
axes[1].scatter(p_va, res, s=6, alpha=0.35)
axes[1].axhline(0, color="k", lw=1)
axes[1].set(xlabel="prediksi", ylabel="residual (y − ŷ)", title="Global L2: residual plot")
plt.tight_layout()
fig.savefig(FIG_DIR / "global_pred_vs_actual_residual.png", bbox_inches="tight")
plt.show()

# %%
J_star = objective(fitted["Scratch OLS (normal eq.)"], X_tr, y_tr, "l2", 0.0)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for lr_mult in [0.25, 0.5, 1.0, 1.9]:
    m = LinearRegression(solver="batch", lr=lr_mult / L_tr, epochs=1500, tol=None).fit(X_tr, y_tr)
    axes[0].semilogy(np.array(m.loss_history_) - J_star + 1e-12, label=f"batch, lr = {lr_mult}/L")
mb = fitted["Scratch OLS (mini-batch GD)"]
axes[0].semilogy(np.arange(len(mb.loss_history_)) * 25, np.array(mb.loss_history_) - J_star + 1e-12,
                 "k:", label="mini-batch (epoch × 25)")
axes[0].set(xlabel="epoch", ylabel="J − J* (log)", title="OLS: konvergensi gradient descent")
axes[0].legend(fontsize=8)
for name, style in [("Scratch L1 proximal (batch GD)", "-"), ("Scratch L1 subgradien (batch GD)", "--")]:
    hist = np.array(fitted[name].loss_history_)
    axes[1].semilogy(hist - objective(sk_lasso, X_tr, y_tr, "l1", LAM_L1) + 1e-12, style, label=name.replace("Scratch ", ""))
axes[1].set(xlabel="epoch", ylabel="J − J*_Lasso (log)", title=f"L1 (λ = {LAM_L1}): proximal vs subgradien")
axes[1].legend(fontsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "gd_loss_curves.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Struktur model (5-fold CV)
#
# - **(a) global**: satu model.
# - **(b) global + interaksi posisi × atribut**.
# - **(c) per kelompok**: 4 model (Kiper/Bek/Gelandang/Penyerang).
# - **(d) per posisi**: 12 model; posisi dengan < 300 baris memakai model kelompoknya.
#
# `null=max`: baris posisi null diprediksi dengan semua model posisi lapangan, lalu diambil maksimumnya.
# λ tiap varian di-tune dengan normal equation.

# %%
class GlobalModel:
    def __init__(self, **params):
        self.params = params

    def fit(self, X, y, positions):
        self.model_ = LinearRegression(**self.params).fit(X, y)
        return self

    def predict(self, X, positions, imputed):
        return self.model_.predict(X)


class GroupedLinearRegression:
    def __init__(self, level="posisi", min_rows=300, null_strategy="centroid", **params):
        self.level, self.min_rows, self.null_strategy, self.params = level, min_rows, null_strategy, params

    def fit(self, X, y, positions):
        positions = np.asarray(positions, dtype=object)
        groups = np.array([GROUP_MAP[p] for p in positions], dtype=object)
        self.route_, self.models_ = {}, {}
        for p in sorted(GROUP_MAP):
            use_pos = self.level == "posisi" and int(np.sum(positions == p)) >= self.min_rows
            self.route_[p] = p if use_pos else GROUP_MAP[p]
        for key in sorted(set(self.route_.values())):
            mask = positions == key if key in GROUP_MAP else groups == key
            self.models_[key] = LinearRegression(**self.params).fit(X[mask], y[mask])
        return self

    def predict(self, X, positions, imputed):
        keys = np.array([self.route_[p] for p in positions], dtype=object)
        pred = np.empty(len(X))
        for key, model in self.models_.items():
            mask = keys == key
            if mask.any():
                pred[mask] = model.predict(X[mask])
        if self.null_strategy == "max":
            rows = np.asarray(imputed) & (np.asarray(positions, dtype=object) != "Kiper")
            if rows.any():
                outfield = sorted({self.route_[p] for p in GROUP_MAP if GROUP_MAP[p] != "Kiper"})
                pred[rows] = np.max([self.models_[k].predict(X[rows]) for k in outfield], axis=0)
        return pred


def make_model(kind, null_strategy="centroid", **params):
    if kind == "global":
        return GlobalModel(**params)
    return GroupedLinearRegression(level=kind, null_strategy=null_strategy, **params)

# %%
FOLDS = kfold_indices(len(train), k=5, seed=SEED)
_fold_cache = {}


def pipe_transform(p, df):
    return p.transform(df, soft_position=p.position_interactions)


def prepare_folds(pipe_kwargs):
    key = json.dumps(pipe_kwargs, sort_keys=True)
    if key in _fold_cache:
        return _fold_cache[key]
    folds = []
    for tr_idx, va_idx in FOLDS:
        t0 = time.perf_counter()
        dtr, dva = train.iloc[tr_idx], train.iloc[va_idx]
        p = RegressionPipeline(**pipe_kwargs).fit(dtr)
        Xtr, _ = pipe_transform(p, dtr)
        Xva, _ = pipe_transform(p, dva)
        known_va = dva["posisi_utama"].notna().to_numpy()
        guess = p.guess_positions(dva[known_va])
        truth = dva.loc[known_va, "posisi_utama"].to_numpy()
        folds.append({
            "va_idx": va_idx, "Xtr": Xtr, "Xva": Xva, "ytr": y_all[tr_idx], "yva": y_all[va_idx],
            "pos_tr": p.impute_positions(dtr), "pos_va": p.impute_positions(dva), "imp_va": ~known_va,
            "acc_pos": float(np.mean(guess == truth)),
            "acc_grp": float(np.mean([GROUP_MAP[g] == GROUP_MAP[t] for g, t in zip(guess, truth)])),
            "acc_gk": float(np.mean((guess == "Kiper") == (truth == "Kiper"))),
            "pipe_secs": time.perf_counter() - t0, "n_features": Xtr.shape[1],
        })
    _fold_cache[key] = folds
    return folds


def run_cv(pipe_kwargs, kind, null_strategy="centroid", **params):
    folds = prepare_folds(pipe_kwargs)
    oof = np.empty(len(train))
    fold_rmse, fit_secs = [], []
    for f in folds:
        t0 = time.perf_counter()
        try:
            model = make_model(kind, null_strategy, **params).fit(f["Xtr"], f["ytr"], f["pos_tr"])
        except FloatingPointError:
            return {"rmse_mean": np.inf, "rmse_std": np.nan, "diverged": True}
        fit_secs.append(time.perf_counter() - t0)
        pred = model.predict(f["Xva"], f["pos_va"], f["imp_va"])
        oof[f["va_idx"]] = pred
        fold_rmse.append(rmse(f["yva"], pred))
    imputed = train["posisi_utama"].isna().to_numpy()
    return {"rmse_mean": float(np.mean(fold_rmse)), "rmse_std": float(np.std(fold_rmse)), "fold_rmse": fold_rmse,
            "rmse_known": rmse(y_all[~imputed], oof[~imputed]), "rmse_imputed": rmse(y_all[imputed], oof[imputed]),
            "fit_secs": float(np.mean(fit_secs)), "pipe_secs": float(np.mean([f["pipe_secs"] for f in folds])),
            "n_features": folds[0]["n_features"], "oof": oof, "diverged": False}

# %% [markdown]
# ### Akurasi imputasi posisi (centroid)
# Posisi baris validasi yang diketahui ditebak lalu dibandingkan dengan posisi asli.

# %%
base_folds = prepare_folds({})
acc_tbl = pd.DataFrame({"akurasi posisi (12)": [f["acc_pos"] for f in base_folds],
                        "akurasi kelompok (4)": [f["acc_grp"] for f in base_folds],
                        "akurasi kiper vs bukan": [f["acc_gk"] for f in base_folds]},
                       index=[f"fold {i + 1}" for i in range(len(base_folds))])
acc_tbl.loc["mean"] = acc_tbl.mean()
acc_tbl.loc["std"] = acc_tbl.iloc[:-1].std(ddof=0)
show(acc_tbl.round(4), "acc_tbl")

# %%
VARIANTS = {
    "(a) global": dict(pipe={}, kind="global"),
    "(b) global + interaksi posisi": dict(pipe={"interaction": "posisi"}, kind="global"),
    "(c) per kelompok": dict(pipe={}, kind="kelompok"),
    "(c) per kelompok, null=max": dict(pipe={}, kind="kelompok", null_strategy="max"),
    "(d) per posisi": dict(pipe={}, kind="posisi"),
    "(d) per posisi, null=max": dict(pipe={}, kind="posisi", null_strategy="max"),
}
LAMBDA_GRID = {
    "global": [0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
    "interaksi": [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    "grouped": [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
}


def lambda_grid(v):
    return LAMBDA_GRID["interaksi" if v["pipe"] else ("global" if v["kind"] == "global" else "grouped")]


tuning_rows, best = [], {}
for name, v in VARIANTS.items():
    for lam in lambda_grid(v):
        params = {"solver": "normal", "penalty": "l2" if lam > 0 else None, "lambda_": lam}
        r = run_cv(v["pipe"], v["kind"], v.get("null_strategy", "centroid"), **params)
        tuning_rows.append({"varian": name, "lambda_": lam, "rmse_mean": r["rmse_mean"], "rmse_std": r["rmse_std"]})
        if name not in best or r["rmse_mean"] < best[name]["rmse_mean"]:
            best[name] = {**r, "lambda_": lam, "params": params, **v}
tuning_tbl = pd.DataFrame(tuning_rows)
tuning_tbl.to_csv(TMP_DIR / "tuning_lambda_varian.csv", index=False)
show(tuning_tbl.pivot(index="lambda_", columns="varian", values="rmse_mean").round(4), "tuning_tbl")

# %%
variant_tbl = pd.DataFrame([{
    "varian": name, "λ terbaik": b["lambda_"], "n_fitur": b["n_features"],
    "RMSE CV mean": b["rmse_mean"], "RMSE CV std": b["rmse_std"],
    "RMSE posisi diketahui": b["rmse_known"], "RMSE posisi imputasi": b["rmse_imputed"],
    "fit (s/fold)": b["fit_secs"], "pipeline (s/fold)": b["pipe_secs"],
} for name, b in best.items()]).set_index("varian")
variant_tbl.to_csv(TMP_DIR / "perbandingan_varian.csv")
show(variant_tbl.round(4), "variant_tbl")

fig, ax = plt.subplots(figsize=(9, 4))
order = variant_tbl.sort_values("RMSE CV mean").index
ax.barh(order, variant_tbl.loc[order, "RMSE CV mean"], xerr=variant_tbl.loc[order, "RMSE CV std"], color="#4C72B0")
for i, v in enumerate(variant_tbl.loc[order, "RMSE CV mean"]):
    ax.text(v + 0.02, i, f"{v:.3f}", va="center")
ax.invert_yaxis()
ax.set(xlabel="RMSE 5-fold CV (mean ± std)", title="Perbandingan struktur model (λ terbaik tiap varian)")
plt.tight_layout()
fig.savefig(FIG_DIR / "perbandingan_varian_cv.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# Interaksi posisi × atribut (b) jauh lebih baik dari model global, sesuai rumus overall FIFA yang
# bobot atributnya berbeda per posisi. Baris dengan posisi null tetap menjadi sumber error terbesar.

# %% [markdown]
# ## 4. Tuning gradient descent, L1, dan post-processing
# Pada struktur terbaik bagian 3: grid lr × λ untuk batch GD, grid lr untuk mini-batch, grid λ untuk L1 proximal.

# %%
best_struct_name = variant_tbl["RMSE CV mean"].idxmin()
bs = best[best_struct_name]
print("Struktur terbaik:", best_struct_name, "| λ =", bs["lambda_"], "| RMSE CV =", round(bs["rmse_mean"], 4))

GD_EPOCHS = 1000
LR_GRID_BATCH, LAM_GRID_BATCH = [0.01, 0.03, 0.06, 0.1, 0.2], [1e-4, 1e-3]
LR_GRID_MB, LAM_GRID_L1 = [0.001, 0.003, 0.01], [1e-4, 1e-3, 3e-3, 1e-2]
GD_KEYS = ("rmse_mean", "rmse_std", "fit_secs", "diverged")


def gd_cv(solver_label, lr, lam, **params):
    r = run_cv(bs["pipe"], bs["kind"], bs.get("null_strategy", "centroid"), lr=lr, lambda_=lam, **params)
    return {"solver": solver_label, "lr": lr, "lambda_": lam, **{k: r.get(k) for k in GD_KEYS}}


gd_rows = []
for lr in LR_GRID_BATCH:
    for lam in LAM_GRID_BATCH:
        gd_rows.append(gd_cv("batch L2", lr, lam, solver="batch", penalty="l2", epochs=GD_EPOCHS, tol=1e-9))
for lr in LR_GRID_MB:
    gd_rows.append(gd_cv("minibatch L2", lr, bs["lambda_"] or 1e-4, solver="minibatch", penalty="l2",
                         batch_size=64, epochs=100, tol=None, random_state=SEED))
for lam in LAM_GRID_L1:
    gd_rows.append(gd_cv("batch L1 proximal", 0.03, lam, solver="batch", penalty="l1", l1_method="proximal",
                         epochs=GD_EPOCHS, tol=1e-9))
gd_tbl = pd.DataFrame(gd_rows)
gd_tbl.to_csv(TMP_DIR / "tuning_gd.csv", index=False)
show(gd_tbl.round(4), "gd_tbl")

# %% [markdown]
# - lr terbaik adalah yang terbesar yang tidak divergen; lr kecil belum konvergen dalam anggaran epoch.
# - GD mendekati tapi tidak melampaui normal equation (objektif sama).
# - L1 tidak membantu karena hampir semua atribut dipakai dalam rumus rating.

# %%
def post_cv(oof, how):
    scores = []
    for tr_idx, va_idx in FOLDS:
        p = oof[va_idx].copy()
        if how in ("clip", "clip+round"):
            p = np.clip(p, y_all[tr_idx].min(), y_all[tr_idx].max())
        if how in ("round", "clip+round"):
            p = np.round(p)
        scores.append(rmse(y_all[va_idx], p))
    return np.mean(scores), np.std(scores)


post_tbl = pd.DataFrame([{"post-processing": h, **dict(zip(["RMSE CV mean", "RMSE CV std"], post_cv(bs["oof"], h)))}
                         for h in ["none", "clip", "round", "clip+round"]]).set_index("post-processing")
POST = "clip" if post_tbl.loc["clip", "RMSE CV mean"] < post_tbl.loc["none", "RMSE CV mean"] else "none"
print("Post-processing dipakai:", POST, "(prediksi tidak pernah dibulatkan)")
show(post_tbl.round(5), "post_tbl")

# %% [markdown]
# ## 5. Model v4 (model final)
#
# Target adalah *overall* FIFA. Di FIFA, nilai pasar dihitung dari overall, usia, potensi, dan posisi,
# sehingga lv = log(nilai_pasar) bersama usia dan potensi bisa "dibalik" untuk menebak overall.
# Overall sendiri adalah jumlah berbobot atribut dengan bobot berbeda per posisi.
#
# Fitur (`RegressionPipeline`):
# - **Basis nilai pasar**: polinom lv/pot dan polinom per usia 17..36. Jika nilai_pasar kosong, lv diisi
#   dari regresi klausul_pelepasan; jika keduanya kosong, dari atribut + usia + potensi.
# - **Interaksi posisi**: m_p dan m_p × atribut/100 (12 posisi × 34 atribut).
# - **Posisi null**: softmax regression from scratch; bobot
#   w_p ∝ P(p) · exp(−½((pred_attr_p − pred_value)/σ)²) dipakai sebagai m_p.
# - **Atribut null**: regresi dari atribut lain + posisi.
# - **Nilai pasar × kelompok posisi**.
# - Semua kolom distandarisasi, lalu L2 normal equation. Prediksi di-clip, tidak dibulatkan.
#
# Tiap perbaikan diuji secara greedy dan hanya dipertahankan jika RMSE CV turun.

# %%
_fold_cache.clear()  # matriks bagian 3-4 tidak dipakai lagi
_skill = RegressionPipeline().fit(train).skill_cols_
imputed_mask = train["posisi_utama"].isna().to_numpy()
_nv, _kl = train["nilai_pasar"], train["klausul_pelepasan"]
_nv_bad, _kl_ok = (_nv.isna() | (_nv == 0)).to_numpy(), _kl.notna().to_numpy()
_attr_null = train[_skill].isna().any(axis=1).to_numpy()
V4_GROUPS = {
    "lengkap": ~imputed_mask & ~_attr_null & ~_nv_bad,
    "nilai dari klausul": _nv_bad & _kl_ok,
    "atribut null": _attr_null,
    "nilai+klausul null": _nv_bad & ~_kl_ok,
    "posisi null": imputed_mask,
}
print("n per kelompok:", {g: int(m.sum()) for g, m in V4_GROUPS.items()})


def group_rmse(oof):
    return {g: rmse(y_all[m], oof[m]) for g, m in V4_GROUPS.items()}


V4_BASE = {"value_features": True, "position_interactions": True, "pos_imputer": "softmax",
           "pos_lambda": 1e-4, "pos_sigma": 1.0, "klausul_impute": "regresi"}
V4_STEPS = [
    ("basis (softmax + σ + klausul regresi)", {}),
    ("+ imputasi atribut regresi", {"attr_impute": "regresi"}),
    ("+ gaji di imputasi lv", {"lv_impute_gaji": True}),
    ("+ one-hot reputasi", {"rep_onehot": True}),
    ("+ nilai pasar × kelompok", {"value_pos": "kelompok"}),
    ("+ nilai pasar × posisi", {"value_pos": "posisi"}),
]
N_FOLD_TR = len(FOLDS[0][0])
V4_ALPHA = 1.0  # skala alpha Ridge; lambda_ = alpha / n


def v4_params(alpha):
    return {"solver": "normal", "penalty": "l2", "lambda_": alpha / N_FOLD_TR}


def _drop_cache(pipe_kwargs):
    _fold_cache.pop(json.dumps(pipe_kwargs, sort_keys=True), None)


v4_rows, v4_best = [], None
for name, delta in V4_STEPS:
    cand = (v4_best["pipe"] if v4_best else V4_BASE) | delta
    r = run_cv(cand, "global", **v4_params(V4_ALPHA))
    accepted = v4_best is None or r["rmse_mean"] < v4_best["rmse_mean"]
    v4_rows.append({"langkah": name, "diterima": accepted, "RMSE CV mean": r["rmse_mean"],
                    "RMSE CV std": r["rmse_std"], **group_rmse(r["oof"]), "n_fitur": r["n_features"]})
    if accepted:
        if v4_best is not None:
            _drop_cache(v4_best["pipe"])
        v4_best = {**r, "pipe": cand}
    else:
        _drop_cache(cand)
v4_tbl = pd.DataFrame(v4_rows).set_index("langkah")
v4_tbl.to_csv(TMP_DIR / "v4_greedy.csv")
show(v4_tbl.round(4), "v4_tbl (RMSE CV per kelompok)")
print("Konfigurasi v4:", json.dumps({k: v for k, v in v4_best["pipe"].items() if V4_BASE.get(k) != v}))

# %%
v4_alpha_rows = []
for a in [1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0]:
    r = run_cv(v4_best["pipe"], "global", **v4_params(a))
    v4_alpha_rows.append({"alpha_ridge": a, "lambda_": a / N_FOLD_TR, "RMSE CV mean": r["rmse_mean"],
                          "RMSE CV std": r["rmse_std"], "oof": r["oof"]})
v4_alpha_tbl = pd.DataFrame(v4_alpha_rows)
show(v4_alpha_tbl.drop(columns="oof").round(5), "v4_alpha_tbl")
_b = v4_alpha_tbl.loc[v4_alpha_tbl["RMSE CV mean"].idxmin()]
V4 = {"pipe": v4_best["pipe"], "alpha": float(_b["alpha_ridge"]), "params": v4_params(float(_b["alpha_ridge"])),
      "rmse_mean": float(_b["RMSE CV mean"]), "rmse_std": float(_b["RMSE CV std"]), "oof": _b["oof"]}
print(f"v4: alpha={V4['alpha']:g} | RMSE CV {V4['rmse_mean']:.4f} ± {V4['rmse_std']:.4f}")
show(pd.Series(group_rmse(V4["oof"])).round(4), "RMSE CV v4 per kelompok")

# %% [markdown]
# ## 6. Pemilihan model final
# Kriteria: RMSE 5-fold CV terkecil.

# %%
candidates = [{"nama": f"{n} | normal eq. λ={b['lambda_']:g}", "rmse_mean": b["rmse_mean"], "rmse_std": b["rmse_std"]}
              for n, b in best.items()]
candidates += [{"nama": f"{best_struct_name} | {r['solver']} lr={r['lr']} λ={r['lambda_']:g}",
                "rmse_mean": r["rmse_mean"], "rmse_std": r["rmse_std"]} for r in gd_rows if not r["diverged"]]
candidates.append({"nama": f"v4 | normal eq. L2 α={V4['alpha']:g}", "rmse_mean": V4["rmse_mean"], "rmse_std": V4["rmse_std"]})
cand_tbl = pd.DataFrame(candidates).sort_values("rmse_mean").reset_index(drop=True)
show(cand_tbl.head(10).round(4), "cand_tbl")
assert cand_tbl.iloc[0]["nama"].startswith("v4")
FINAL = {"nama": cand_tbl.iloc[0]["nama"], "pipe": V4["pipe"], "params": V4["params"],
         "rmse_mean": V4["rmse_mean"], "rmse_std": V4["rmse_std"]}
print("MODEL FINAL:", FINAL["nama"])
print(f"RMSE CV = {FINAL['rmse_mean']:.4f} ± {FINAL['rmse_std']:.4f} | post-processing: {POST}")
print(f"Estimasi skor = clip(1 - RMSE/{BASELINE_RMSE}, 0, 1) = {np.clip(1 - FINAL['rmse_mean'] / BASELINE_RMSE, 0, 1):.4f}")

# %% [markdown]
# ## 7. Retrain di seluruh train dan submisi

# %%
final_pipe = RegressionPipeline(**FINAL["pipe"]).fit(train)
X_full, final_features = pipe_transform(final_pipe, train)
X_test, _ = pipe_transform(final_pipe, test)

t0 = time.perf_counter()
final_model = LinearRegression(**FINAL["params"]).fit(X_full, y_all)
print(f"waktu training final: {time.perf_counter() - t0:.2f}s | {len(final_features)} fitur")


def postprocess(p):
    return np.clip(p, y_all.min(), y_all.max()) if POST == "clip" else p


pred_test = postprocess(final_model.predict(X_test))
print(f"RMSE train (in-sample): {rmse(y_all, postprocess(final_model.predict(X_full))):.4f}")

submission = sample_sub[["id"]].merge(pd.DataFrame({"id": test["id"].to_numpy(), "target": pred_test}), on="id", how="left")
assert list(submission.columns) == list(sample_sub.columns)
assert len(submission) == len(sample_sub) and submission["target"].notna().all()
SUB_PATH = OUT / "submission_regresi.csv"
submission.to_csv(SUB_PATH, index=False)
print(SUB_PATH.relative_to(ROOT), submission.shape)
show(submission.head(), "submission")

# %%
final_dir = MODEL_DIR / "final"
final_model.save(final_dir / "linreg")
summary = {"model": FINAL["nama"], "linreg_params": FINAL["params"], "pipeline_params": final_pipe.get_params(),
           "n_features": len(final_features), "post_processing": POST,
           "cv_rmse_mean": FINAL["rmse_mean"], "cv_rmse_std": FINAL["rmse_std"], "seed": SEED}
(final_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
assert np.array_equal(postprocess(LinearRegression.load(final_dir / "linreg").predict(X_test)), pred_test)
print("Model tersimpan di", final_dir.relative_to(ROOT), "| reload identik: OK")

# %%
oof_final = postprocess(V4["oof"])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].scatter(y_all[~imputed_mask], oof_final[~imputed_mask], s=4, alpha=0.3, label="posisi diketahui")
axes[0].scatter(y_all[imputed_mask], oof_final[imputed_mask], s=8, alpha=0.6, color="#DD8452", label="posisi null")
lims = [y_all.min() - 1, y_all.max() + 1]
axes[0].plot(lims, lims, "k--", lw=1)
axes[0].set(xlabel="target asli", ylabel="prediksi out-of-fold", title=f"Model final: predicted vs actual (RMSE CV {FINAL['rmse_mean']:.3f})")
axes[0].legend()
axes[1].scatter(oof_final, y_all - oof_final, s=4, alpha=0.3)
axes[1].axhline(0, color="k", lw=1)
axes[1].set(xlabel="prediksi out-of-fold", ylabel="residual (y − ŷ)", title="Model final: residual plot (5-fold CV)")
plt.tight_layout()
fig.savefig(FIG_DIR / "final_pred_vs_actual_residual.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Verifikasi: batch GD mencapai loss normal equation
# Isi `GD_CHECK_EPOCHS = 0` untuk melewati cek ini.

# %%
GD_CHECK_EPOCHS = 20_000
if GD_CHECK_EPOCHS:
    L_full = float(np.linalg.eigvalsh(X_full.T @ X_full / len(X_full)).max())
    t0 = time.perf_counter()
    gd_check = LinearRegression(solver="batch", penalty=final_model.penalty, lambda_=final_model.lambda_,
                                lr=1.0 / L_full, epochs=GD_CHECK_EPOCHS, tol=1e-13).fit(X_full, y_all)
    J_ne, J_gd = final_model.loss_history_[-1], gd_check.loss_history_[-1]
    print(f"J normal eq. = {J_ne:.6f} | J GD = {J_gd:.6f} | selisih relatif = {abs(J_gd - J_ne) / J_ne:.2e} | "
          f"{gd_check.n_iter_} epoch, {time.perf_counter() - t0:.0f}s")
    print(f"RMSE train: normal eq. {rmse(y_all, final_model.predict(X_full)):.4f} | GD {rmse(y_all, gd_check.predict(X_full)):.4f}")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.semilogy(np.array(gd_check.loss_history_) - J_ne + 1e-12)
    ax.set(xlabel="epoch", ylabel="J_GD − J_normal (log)", title="Konvergensi batch GD ke solusi normal equation")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "final_gd_vs_normal.png", bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 8. Reproducibility

# %%
print("sha256 submission:", hashlib.sha256(SUB_PATH.read_bytes()).hexdigest())
