from __future__ import annotations

import numpy as np

from .dtl_c45 import Split, split_criteria


def _siapkan_data(x, y, w, n_classes):
    diketahui = ~np.isnan(x)
    missing_class_weights = np.bincount(y[~diketahui], weights=w[~diketahui], minlength=n_classes)

    x_k, y_k, w_k = x[diketahui], y[diketahui], w[diketahui]

    urutan = np.argsort(x_k, kind="stable")
    x_k, y_k, w_k = x_k[urutan], y_k[urutan], w_k[urutan]

    bobot_kelas = np.zeros((len(x_k), n_classes))
    bobot_kelas[np.arange(len(x_k)), y_k] = w_k
    kiri_kumulatif = np.cumsum(bobot_kelas, axis=0)

    return x_k, y_k, kiri_kumulatif, missing_class_weights


def _entropy_per_baris(bobot: np.ndarray) -> np.ndarray:
    """Entropy untuk SETIAP baris matriks bobot per kelas.

    bobot  : (m, K), bobot per kelas untuk m kelompok
    return : (m,),   entropy setiap kelompok; kelompok dengan total bobot 0 -> entropy 0
    """
    total = np.sum(bobot, axis=1, keepdims=True)
    p = np.divide(bobot, total, out=np.zeros_like(bobot, dtype=float), where=total > 0)
    log_p = np.log2(p, out=np.zeros_like(p), where=p > 0)

    return -(p * log_p).sum(axis=1)


def best_numeric_split(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_classes: int,
    min_samples_leaf: float,
    feature: int = 0,
) -> Split | None:

    x_k, y_k, kiri_kumulatif, missing_class_weights = _siapkan_data(
        x, y, w, n_classes
    )

    if len(x_k) < 2:
        return None

    total = kiri_kumulatif[-1]
    kiri = kiri_kumulatif[:-1]
    kanan = total - kiri

    nilai_berbeda = x_k[:-1] != x_k[1:]

    kiri_cukup = kiri.sum(axis=1) >= min_samples_leaf
    kanan_cukup = kanan.sum(axis=1) >= min_samples_leaf

    sah = nilai_berbeda & kiri_cukup & kanan_cukup

    if not sah.any():
        return None

    bobot_kiri = kiri.sum(axis=1)
    bobot_kanan = kanan.sum(axis=1)
    bobot_total = total.sum()

    entropy_awal = _entropy_per_baris(total.reshape(1, -1))[0]

    sisa = (
        (bobot_kiri / bobot_total)
        * _entropy_per_baris(kiri)
        +
        (bobot_kanan / bobot_total)
        * _entropy_per_baris(kanan)
    )

    gain = entropy_awal - sisa

    gain = np.where(sah, gain, -np.inf)
    i = int(np.argmax(gain))

    threshold = x_k[i] + (x_k[i + 1] - x_k[i]) / 2

    cabang = np.vstack([kiri[i], kanan[i]])

    gain_resmi, gain_ratio = split_criteria(
        cabang, missing_class_weights
    )

    branch_fractions = np.array([
        bobot_kiri[i],
        bobot_kanan[i]
    ]) / bobot_total

    return Split(
        feature=feature,
        kind="numeric",
        gain=gain_resmi,
        gain_ratio=gain_ratio,
        threshold=threshold,
        branch_fractions=branch_fractions,
    )


def apply_split(
    x: np.ndarray,
    w: np.ndarray,
    split: Split
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Kembalikan [(indeks_baris, bobot_baru), ...] untuk setiap cabang.

    Baris diketahui masuk ke cabangnya dengan bobot utuh.
    Baris NaN (dan nilai kategorikal yang tidak dikenal) masuk ke SEMUA cabang
    dengan bobot w * branch_fractions[i].
    """
    diketahui = ~np.isnan(x)

    if split.kind == "numeric":
        indeks_per_cabang = [
            np.where(diketahui & (x <= split.threshold))[0],
            np.where(diketahui & (x > split.threshold))[0],
        ]
        dikenal = diketahui
    else:
        indeks_per_cabang = [np.where(x == nilai)[0] for nilai in split.values]
        dikenal = np.isin(x, split.values)

    indeks_missing = np.where(~dikenal)[0]

    hasil = []
    for i, indeks_cabang in enumerate(indeks_per_cabang):
        indeks = np.concatenate([indeks_cabang, indeks_missing])
        bobot_baru = np.concatenate([
            w[indeks_cabang],
            w[indeks_missing] * split.branch_fractions[i],
        ])
        hasil.append((indeks, bobot_baru))

    return hasil


def prune(root, confidence: float = 0.25):
    """Pessimistic pruning ala C4.5, cukup membaca Node.class_weights."""
    raise NotImplementedError


if __name__ == "__main__":
    x = np.array([8, 1, 9, 3, 2, 5], dtype=float)
    y = np.array([1, 0, 0, 1, 0, 1])
    w = np.ones(6)

    print(_entropy_per_baris(np.array([[3, 3], [2, 0], [1, 3]], dtype=float)))

    split = best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4))

    x_nan = np.append(x, np.nan)
    y_nan = np.append(y, 1)
    split = best_numeric_split(x_nan, y_nan, np.ones(7), n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4), split.branch_fractions)

    split = best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=3)
    print(split.threshold, round(split.gain, 4))

    print(best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=4))

    x_biner = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    y_biner = np.array([0, 0, 1, 1, 0, 1])
    split = best_numeric_split(x_biner, y_biner, np.ones(6), n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4))

    hasil = apply_split(x_nan, np.ones(7), best_numeric_split(x_nan, y_nan, np.ones(7), 2, 1))
    print(sum(bobot.sum() for _, bobot in hasil))