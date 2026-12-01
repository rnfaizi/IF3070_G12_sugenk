"""Metrik evaluasi bersama (klasifikasi dan regresi).

Pemilik: A (klasifikasi), E (regresi).
"""

import numpy as np


# ---------------------------------------------------------------------------- regresi (E)
def _as_float_arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Ukuran berbeda: {y_true.shape} vs {y_pred.shape}")
    return y_true, y_pred


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error: (1/n) sum |y - y_hat|."""
    y_true, y_pred = _as_float_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error: sqrt((1/n) sum (y - y_hat)^2). Metrik Kaggle regresi."""
    y_true, y_pred = _as_float_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true, y_pred) -> float:
    """Koefisien determinasi: 1 - SS_res / SS_tot.

    1 = sempurna, 0 = setara menebak rata-rata y_true, negatif = lebih buruk dari rata-rata.
    """
    y_true, y_pred = _as_float_arrays(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
