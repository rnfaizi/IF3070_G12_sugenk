from __future__ import annotations

import numpy as np
import math
from statistics import NormalDist

from .dtl_c45 import Split, split_criteria, Node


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


# Pessimistic pruning C4.5.
# Rumus batas atas error (pendekatan normal) diadaptasi dari:
#   I. H. Witten, E. Frank, M. A. Hall, "Data Mining: Practical Machine Learning
#   Tools and Techniques", 3rd ed., Morgan Kaufmann, 2011, bagian pruning C4.5.
# Konsep pessimistic pruning: J. R. Quinlan, "C4.5: Programs for Machine Learning",
#   Morgan Kaufmann, 1993.


def _batas_atas_error(E: float, N: float, z: float) -> float:
    """Perkiraan pesimis tingkat error U untuk node dengan N bobot dan E bobot salah."""
    f = E / N
    return (
        f + z * z / (2 * N) + z * math.sqrt(f / N - f * f / N + z * z / (4 * N * N))
    ) / (1 + z * z / N)


def _error_sebagai_leaf(node: Node, z: float) -> float:
    """Perkiraan pesimis JUMLAH error kalau node ini dijadikan leaf: N * U."""
    N = node.class_weights.sum()

    # N <= 0 (cabang kosong), return 0.0
    if N <= 0 :
        return 0.0

    E = N - node.class_weights.max()

    return N * _batas_atas_error(E, N, z)


def _prune_node(node: Node, z: float) -> float:
    """Pangkas pohon dari bawah ke atas.

    Return: perkiraan pesimis jumlah error untuk node ini SETELAH dipangkas.
    """
    if node.is_leaf :
        return _error_sebagai_leaf(node, z)

    error_cabang = sum(_prune_node(anak, z) for anak in node.children)
    error_leaf = _error_sebagai_leaf(node, z)

    if error_leaf <= error_cabang :
        node.split = None
        node.children = []
        return error_leaf
    else :
        return error_cabang


def prune(root: Node, confidence: float = 0.25) -> Node:
    """Pessimistic pruning ala C4.5. Mengubah pohon secara langsung dan mengembalikan root."""
    z = NormalDist().inv_cdf(1 - confidence)   # CF 0,25 -> z ≈ 0,6745
    _prune_node(root, z)
    return root


if __name__ == "__main__":
    # -------------------------------------------------------------------
    # Uji split numerik
    # -------------------------------------------------------------------
    x = np.array([8, 1, 9, 3, 2, 5], dtype=float)
    y = np.array([1, 0, 0, 1, 0, 1])           # 0 = N, 1 = Y
    w = np.ones(6)

    print("== Split numerik ==")
    print(_entropy_per_baris(np.array([[3, 3], [2, 0], [1, 3]], dtype=float)))
    # harapan: [1. 0. 0.811]

    split = best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4))
    # harapan: 2.5 0.4591

    x_nan = np.append(x, np.nan)
    y_nan = np.append(y, 1)
    split = best_numeric_split(x_nan, y_nan, np.ones(7), n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4), split.branch_fractions)
    # harapan: 2.5 0.3936 [0.333 0.667]

    split = best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=3)
    print(split.threshold, round(split.gain, 4))
    # harapan: 4.0 0.0817

    print(best_numeric_split(x, y, w, n_classes=2, min_samples_leaf=4))
    # harapan: None

    x_biner = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    y_biner = np.array([0, 0, 1, 1, 0, 1])
    split = best_numeric_split(x_biner, y_biner, np.ones(6), n_classes=2, min_samples_leaf=1)
    print(split.threshold, round(split.gain, 4))
    # harapan: 0.5 0.0817

    hasil = apply_split(x_nan, np.ones(7), best_numeric_split(x_nan, y_nan, np.ones(7), 2, 1))
    print(sum(bobot.sum() for _, bobot in hasil))
    # harapan: 7.0

    # -------------------------------------------------------------------
    # Uji pruning (urutan kelas di class_weights: [Y, N])
    # -------------------------------------------------------------------
    def buat_node(bobot):
        return Node(class_weights=np.array(bobot, dtype=float))

    split_dummy = Split(feature=0, kind="categorical", gain=0, gain_ratio=0,
                        values=np.array([0.0, 1.0, 2.0]))
    z = NormalDist().inv_cdf(1 - 0.25)

    print("== Pruning ==")

    # Contoh 1: cabang tidak berguna -> dipangkas
    akar = buat_node([9, 5])
    akar.split = split_dummy
    akar.children = [buat_node([4, 2]), buat_node([1, 1]), buat_node([4, 2])]
    prune(akar)
    print(akar.is_leaf, round(_error_sebagai_leaf(akar, z), 3))
    # harapan: True 6.255

    # Contoh 2 (soal latihan): cabang berguna -> dipertahankan
    akar = buat_node([5, 5])
    akar.split = split_dummy
    akar.children = [buat_node([4, 0]), buat_node([1, 4]), buat_node([0, 1])]
    print(round(_prune_node(akar, z), 3), akar.is_leaf)
    # harapan: 2.437 False

    # Contoh 3: dua tingkat -> anak tengah dipangkas, akar dipertahankan
    akar = buat_node([5, 5])
    akar.split = split_dummy
    tengah = buat_node([1, 4])
    tengah.split = split_dummy
    tengah.children = [buat_node([1, 2]), buat_node([0, 1]), buat_node([0, 1])]
    akar.children = [buat_node([4, 0]), tengah, buat_node([0, 1])]
    prune(akar)
    print(akar.is_leaf, tengah.is_leaf)
    # harapan: False True