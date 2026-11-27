"""Tes LinearRegression from scratch. Jalankan: python tests/test_linreg.py

Semua tes memakai data sintetis dengan bobot yang diketahui, tanpa pytest dan tanpa scikit-learn.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.linreg import LinearRegression  # noqa: E402

TRUE_W = np.array([3.0, -2.0, 0.5, 0.0, 0.0])
TRUE_B = 4.0


def make_data(n=500, noise=0.1, seed=0):
    """X standar normal, y = X @ TRUE_W + TRUE_B + noise. Fitur ke-4 dan ke-5 tidak berpengaruh."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(TRUE_W)))
    y = X @ TRUE_W + TRUE_B + noise * rng.normal(size=n)
    return X, y


def test_normal_equation_recovers_known_weights():
    X, y = make_data(noise=0.0)
    m = LinearRegression(solver="normal").fit(X, y)
    assert np.allclose(m.coef_, TRUE_W, atol=1e-10)
    assert abs(m.intercept_ - TRUE_B) < 1e-10


def test_batch_gd_converges_to_normal_equation():
    X, y = make_data()
    ref = LinearRegression(solver="normal").fit(X, y)
    gd = LinearRegression(solver="batch", lr=0.1, epochs=5000, tol=1e-12).fit(X, y)
    assert np.allclose(gd.coef_, ref.coef_, atol=1e-5), (gd.coef_, ref.coef_)
    assert abs(gd.intercept_ - ref.intercept_) < 1e-5
    # Loss batch GD dengan lr kecil tidak boleh naik.
    assert np.all(np.diff(gd.loss_history_) <= 1e-12)


def test_minibatch_gd_close_to_normal_equation():
    X, y = make_data()
    ref = LinearRegression(solver="normal").fit(X, y)
    mb = LinearRegression(solver="minibatch", batch_size=32, lr=0.01, epochs=300, tol=None).fit(X, y)
    # Mini-batch berfluktuasi di sekitar optimum, jadi toleransinya lebih longgar.
    assert np.allclose(mb.coef_, ref.coef_, atol=5e-3), (mb.coef_, ref.coef_)


def test_l2_gd_matches_closed_form():
    X, y = make_data()
    lam = 0.5
    ref = LinearRegression(solver="normal", penalty="l2", lambda_=lam).fit(X, y)
    gd = LinearRegression(solver="batch", penalty="l2", lambda_=lam, lr=0.1, epochs=5000, tol=1e-12).fit(X, y)
    assert np.allclose(gd.coef_, ref.coef_, atol=1e-5)
    assert abs(gd.intercept_ - ref.intercept_) < 1e-5
    # L2 menyusutkan bobot dibanding OLS.
    ols = LinearRegression(solver="normal").fit(X, y)
    assert np.linalg.norm(ref.coef_) < np.linalg.norm(ols.coef_)


def test_intercept_not_regularized():
    """Dengan lambda_ sangat besar, w -> 0 tapi b tetap ke rata-rata y (bukan ke 0)."""
    X, y = make_data()
    y = y + 100.0
    m = LinearRegression(solver="normal", penalty="l2", lambda_=1e8).fit(X, y)
    assert np.abs(m.coef_).max() < 1e-5
    assert abs(m.intercept_ - y.mean()) < 1e-3


def _lasso_kkt_violation(X, y, w, b, lam):
    """Syarat optimalitas Lasso: g_j = (1/n) X_j^T (y - Xw - b).
    w_j != 0 -> g_j = lam * sign(w_j);  w_j == 0 -> |g_j| <= lam. Kembalikan pelanggaran terbesar."""
    g = X.T @ (y - X @ w - b) / len(y)
    nz = w != 0
    v_nz = np.abs(g[nz] - lam * np.sign(w[nz])).max(initial=0.0)
    v_z = np.maximum(np.abs(g[~nz]) - lam, 0.0).max(initial=0.0)
    return max(v_nz, v_z)


def test_l1_proximal_is_sparse_and_optimal():
    X, y = make_data()
    lam = 0.05
    m = LinearRegression(solver="batch", penalty="l1", l1_method="proximal", lambda_=lam,
                         lr=0.1, epochs=5000, tol=1e-14).fit(X, y)
    assert np.all(m.coef_[3:] == 0.0), m.coef_  # fitur noise tepat nol
    assert np.all(m.coef_[:3] != 0.0)
    assert _lasso_kkt_violation(X, y, m.coef_, m.intercept_, lam) < 1e-6


def test_l1_subgradient_close_to_proximal():
    X, y = make_data()
    lam = 0.05
    prox = LinearRegression(solver="batch", penalty="l1", l1_method="proximal", lambda_=lam,
                            lr=0.1, epochs=5000, tol=1e-14).fit(X, y)
    sub = LinearRegression(solver="batch", penalty="l1", l1_method="subgradient", lambda_=lam,
                           lr=0.01, epochs=5000, tol=None).fit(X, y)
    # Subgradien tidak menghasilkan nol tepat (berosilasi di sekitar 0), tapi bobotnya dekat.
    assert np.allclose(sub.coef_, prox.coef_, atol=1e-2), (sub.coef_, prox.coef_)


def test_save_load_identical_predictions():
    X, y = make_data()
    for params in [dict(solver="normal", penalty="l2", lambda_=0.1),
                   dict(solver="minibatch", penalty="l1", l1_method="proximal", lambda_=0.01, epochs=20)]:
        m = LinearRegression(**params).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "linreg"
            m.save(path)
            loaded = LinearRegression.load(path)
        assert np.array_equal(loaded.predict(X), m.predict(X))
        assert loaded.get_params() == m.get_params()
        assert loaded.loss_history_ == list(m.loss_history_)


def test_minibatch_reproducible_with_seed():
    X, y = make_data()
    a = LinearRegression(solver="minibatch", epochs=5, random_state=42).fit(X, y)
    b = LinearRegression(solver="minibatch", epochs=5, random_state=42).fit(X, y)
    c = LinearRegression(solver="minibatch", epochs=5, random_state=7).fit(X, y)
    assert np.array_equal(a.coef_, b.coef_)
    assert not np.array_equal(a.coef_, c.coef_)


def test_invalid_configuration_raises():
    try:
        LinearRegression(solver="normal", penalty="l1")
    except ValueError:
        pass
    else:
        raise AssertionError("normal + l1 seharusnya ValueError")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} tes lolos")
    sys.exit(1 if failed else 0)
