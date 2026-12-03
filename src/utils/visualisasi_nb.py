import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def informasi_mutual(model):
    p_kelas = np.exp(model.priors)
    hasil = []
    for tabel in model.prob_kategori:
        p_v_c = np.exp(tabel)
        p_v = p_kelas @ p_v_c
        with np.errstate(divide="ignore", invalid="ignore"):
            hasil.append(np.nansum(p_kelas[:, None] * p_v_c * np.log2(p_v_c / p_v)))
    return np.array(hasil)


def korelasi_antarfitur(X, y):
    return np.nan_to_num(np.mean([X[y == c].corr(method="spearman").abs().to_numpy() for c in np.unique(y)], axis=0))


def plot_graf_nb(model, nama_fitur, nama_kelas="kelas", top_fitur=None, korelasi=None, top_antarfitur=0, ax=None):
    mi = informasi_mutual(model)
    nama = np.array(nama_fitur)[model.list_idx_categorical]
    urutan = np.argsort(-mi)[:top_fitur]
    sudut = np.pi / 2 - 2 * np.pi * np.arange(len(urutan)) / len(urutan)
    posisi = np.column_stack((np.cos(sudut), np.sin(sudut)))

    if ax is None:
        ax = plt.subplots(figsize=(13, 13))[1]

    if korelasi is not None and top_antarfitur > 0:
        pasangan = []
        for a in range(len(urutan)):
            for b in range(a + 1, len(urutan)):
                pasangan.append((korelasi[model.list_idx_categorical[urutan[a]], model.list_idx_categorical[urutan[b]]], a, b))
        for nilai, a, b in sorted(pasangan, reverse=True)[:top_antarfitur]:
            ax.plot([posisi[a, 0], posisi[b, 0]], [posisi[a, 1], posisi[b, 1]], "--", color="tab:red", linewidth=0.5 + 3 * nilai, alpha=0.6, zorder=1)
            for t in [0.5, 0.35, 0.65, 0.25, 0.75]:
                if np.linalg.norm(posisi[a] + t * (posisi[b] - posisi[a])) > 0.4:
                    break
            ax.text(posisi[a, 0] + t * (posisi[b, 0] - posisi[a, 0]), posisi[a, 1] + t * (posisi[b, 1] - posisi[a, 1]), f"{nilai:.2f}", color="tab:red", fontsize=9, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="tab:red", lw=0.5), zorder=6)

    for i in range(len(urutan)):
        ax.annotate("", xy=posisi[i] * 0.94, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=plt.cm.Blues(0.35 + 0.65 * mi[urutan[i]] / mi.max()), linewidth=0.5 + 7 * mi[urutan[i]] / mi.max(), shrinkA=38, shrinkB=0, mutation_scale=15), zorder=3)
        ax.plot(posisi[i, 0], posisi[i, 1], "o", color="#4a78b5", markersize=6, zorder=5)
        ax.text(posisi[i, 0] * 1.04, posisi[i, 1] * 1.04, f"{nama[urutan[i]]}\nMI = {mi[urutan[i]]:.3f}", fontsize=9, ha="left" if posisi[i, 0] > 0.15 else "right" if posisi[i, 0] < -0.15 else "center", va="bottom" if posisi[i, 1] > 0.15 else "top" if posisi[i, 1] < -0.15 else "center", bbox=dict(boxstyle="round,pad=0.3", fc="#eef4fb", ec="#4a78b5"), zorder=4)

    ax.text(0, 0, nama_kelas, fontsize=12, fontweight="bold", ha="center", va="center", color="white", bbox=dict(boxstyle="circle,pad=0.6", fc="#2b5797", ec="#1b3a66"), zorder=5)

    keterangan = [Line2D([0], [0], color="#2b5797", linewidth=3, label="kelas → fitur, tebal sebanding informasi mutual (bit)")]
    if korelasi is not None and top_antarfitur > 0:
        keterangan.append(Line2D([0], [0], color="tab:red", linestyle="--", linewidth=1.5, label=f"{top_antarfitur} korelasi antarfitur terbesar |ρ| di dalam kelas (diabaikan Naive Bayes)"))
    ax.legend(handles=keterangan, loc="lower center", bbox_to_anchor=(0.5, -0.06), frameon=False, fontsize=10)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax