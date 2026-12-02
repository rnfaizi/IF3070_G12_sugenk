from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

WARNA_KELAS = ("#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1")


@dataclass
class _Kotak:
    node: object
    x: float
    kedalaman: int
    terpotong: bool
    induk: int | None
    label_cabang: str | None


def jumlah_leaf(node) -> int:
    if node.is_leaf:
        return 1
    return sum(jumlah_leaf(anak) for anak in node.children)


def _angka(nilai: float) -> str:
    if abs(nilai - round(nilai)) < 1e-9:
        return f"{nilai:.0f}"
    return f"{nilai:.1f}"


def _label_cabang(split, cabang: int, nama_fitur, nilai_kategori) -> str:
    if split.kind == "numeric":
        tanda = "≤" if cabang == 0 else ">"
        return f"{tanda} {split.threshold:.4g}"
    kode = split.values[cabang]
    nama = nama_fitur[split.feature]
    if nilai_kategori and nama in nilai_kategori:
        return str(nilai_kategori[nama][int(kode)])
    return f"= {kode:g}"


def _warna(class_weights: np.ndarray) -> tuple[float, float, float]:
    proporsi = class_weights / class_weights.sum()
    kelas = int(np.argmax(proporsi))
    n_kelas = len(proporsi)
    kemurnian = (proporsi[kelas] - 1 / n_kelas) / (1 - 1 / n_kelas) if n_kelas > 1 else 1.0
    intensitas = 0.12 + 0.6 * kemurnian
    dasar = np.array(to_rgb(WARNA_KELAS[kelas % len(WARNA_KELAS)]))
    return tuple(1 - intensitas * (1 - dasar))


def _tata_letak(root, n: int, nama_fitur, nilai_kategori) -> list[_Kotak]:
    kotak: list[_Kotak] = []
    posisi_berikut = [0.0]

    def kunjungi(node, kedalaman, induk, label):
        indeks = len(kotak)
        terpotong = not node.is_leaf and kedalaman >= n
        kotak.append(_Kotak(node, 0.0, kedalaman, terpotong, induk, label))
        if node.is_leaf or terpotong:
            kotak[indeks].x = posisi_berikut[0]
            posisi_berikut[0] += 1
            return indeks
        anak_x = []
        for cabang, anak in enumerate(node.children):
            label_anak = _label_cabang(node.split, cabang, nama_fitur, nilai_kategori)
            anak_x.append(kotak[kunjungi(anak, kedalaman + 1, indeks, label_anak)].x)
        kotak[indeks].x = (min(anak_x) + max(anak_x)) / 2
        return indeks

    kunjungi(root, 0, None, None)
    return kotak


def _teks_kotak(model, item: _Kotak, nama_fitur, nama_kelas) -> str:
    node = item.node
    bobot = node.class_weights
    distribusi = "[" + ", ".join(_angka(v) for v in bobot) + "]"
    baris_bobot = f"bobot = {_angka(bobot.sum())}  {distribusi}"
    kelas = nama_kelas[int(np.argmax(bobot))]
    if item.terpotong:
        return "\n".join([
            f"{nama_fitur[node.split.feature]}",
            baris_bobot,
            f"mayoritas: {kelas}",
            f"… {jumlah_leaf(node)} leaf lagi",
        ])
    if node.is_leaf:
        proba = model._leaf_proba(node)
        return "\n".join([
            f"leaf: {kelas}",
            baris_bobot,
            f"P({kelas}) = {proba.max():.3f}",
        ])
    return "\n".join([
        f"{nama_fitur[node.split.feature]}",
        f"gain ratio = {node.split.gain_ratio:.4f}",
        baris_bobot,
        f"mayoritas: {kelas}",
    ])


def plot_pohon(
    model,
    nama_fitur,
    n: int = 3,
    nama_kelas=None,
    nilai_kategori=None,
    judul: str | None = None,
    lebar_per_kotak: float = 2.3,
    tinggi_per_level: float = 1.9,
    ukuran_font: float = 8,
):
    model._check_fitted()
    if n < 0:
        raise ValueError("n tidak boleh negatif.")
    nama_fitur = list(nama_fitur)
    if nama_kelas is None:
        nama_kelas = [str(k) for k in model.classes_]
    nama_kelas = list(nama_kelas)
    if len(nama_kelas) != model.n_classes_:
        raise ValueError(f"nama_kelas harus berisi {model.n_classes_} elemen.")

    kotak = _tata_letak(model.root_, n, nama_fitur, nilai_kategori)
    n_kolom = sum(1 for item in kotak if item.node.is_leaf or item.terpotong)
    n_level = max(item.kedalaman for item in kotak) + 1

    fig, ax = plt.subplots(figsize=(max(6.0, lebar_per_kotak * n_kolom), tinggi_per_level * n_level + 0.8))

    for item in kotak:
        if item.induk is None:
            continue
        induk = kotak[item.induk]
        x0, y0 = induk.x, -induk.kedalaman
        x1, y1 = item.x, -item.kedalaman
        ax.plot([x0, x1], [y0, y1], color="#718096", linewidth=1, zorder=1)
        ax.text(
            x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0), item.label_cabang,
            ha="center", va="center", fontsize=ukuran_font - 0.5, color="#2d3748", zorder=3,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"),
        )

    for item in kotak:
        tebal = "bold" if not (item.node.is_leaf or item.terpotong) else "normal"
        ax.text(
            item.x, -item.kedalaman, _teks_kotak(model, item, nama_fitur, nama_kelas),
            ha="center", va="center", fontsize=ukuran_font, fontweight=tebal, zorder=2,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=_warna(item.node.class_weights),
                edgecolor="#4a5568",
                linestyle="--" if item.terpotong else "-",
                linewidth=1,
            ),
        )

    ax.set_xlim(-0.6, n_kolom - 0.4)
    ax.set_ylim(-(n_level - 1) - 0.6, 0.6)
    ax.axis("off")
    legenda = [
        Patch(facecolor=WARNA_KELAS[i % len(WARNA_KELAS)], alpha=0.7, label=nama)
        for i, nama in enumerate(nama_kelas)
    ]
    legenda.append(Patch(facecolor="white", edgecolor="#4a5568", linestyle="--", label="subtree dipotong"))
    ax.legend(handles=legenda, loc="upper right", fontsize=ukuran_font, frameon=False)
    if judul:
        ax.set_title(judul, fontsize=ukuran_font + 3)
    fig.tight_layout()
    return fig, ax


def ringkasan_top_n(model, nama_fitur, n: int = 3) -> list[dict]:
    model._check_fitted()
    nama_fitur = list(nama_fitur)
    baris = []

    def kunjungi(node, kedalaman):
        if node.is_leaf or kedalaman >= n:
            return
        baris.append({
            "kedalaman": kedalaman,
            "fitur": nama_fitur[node.split.feature],
            "threshold": node.split.threshold,
            "gain": node.split.gain,
            "gain ratio": node.split.gain_ratio,
            "bobot": float(node.class_weights.sum()),
            "leaf di bawahnya": jumlah_leaf(node),
        })
        for anak in node.children:
            kunjungi(anak, kedalaman + 1)

    kunjungi(model.root_, 0)
    return baris
