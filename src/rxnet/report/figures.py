"""Gambar untuk Laporan (RENCANA_IMPLEMENTASI Tahap 8, ABL-10, N-09).

- kurva latih: loss dan akurasi latih serta validasi internal per epoch, paling banyak 3 run per gambar
- grafik garis ablasi: satu kolom per faktor, akurasi validasi internal di baris atas dan waktu per epoch di baris
  bawah. Kedua ukuran tidak digabung dalam satu sumbu ganda.
- heatmap confusion matrix: baris = label, kolom = prediksi, angka jumlah di setiap sel

Warna memakai palet acuan: slot kategorikal 1 sampai 3 (aman untuk buta warna pada semua pasangan) dan ramp biru
sekuensial untuk heatmap. Latih dan validasi dibedakan dengan gaya garis, bukan warna saja. Gambar statis PNG untuk
dokumen cetak, jadi hanya mode terang.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # slot kategorikal 1 sampai 3
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
BAND = "#efefef"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FACTOR_LABEL = {"lr": "Learning rate", "epochs": "Epoch", "batch_size": "Batch size"}
DPI = 150


def _comma(v, _pos=None) -> str:
    """Label sumbu dengan koma desimal seperti di Laporan."""
    return f"{v:.10g}".replace(".", ",")


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(_comma))


def _save(fig, out: str | Path) -> str:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return str(out)


def _num(rows, key):
    return [float(r[key]) for r in rows]


def plot_training_curves(logs: dict[str, list[dict]], title: str, out: str | Path,
                         labels: dict[str, str] | None = None) -> str:
    """logs: run_id -> baris epoch_log.csv. Garis penuh = latih, putus-putus = validasi internal."""
    if not 1 <= len(logs) <= len(SERIES):
        raise ValueError(f"kurva latih memuat 1 sampai {len(SERIES)} run, diberi {len(logs)}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for (rid, rows), color in zip(logs.items(), SERIES):
        ep = [int(r["epoch"]) for r in rows]
        name = (labels or {}).get(rid, rid)
        for ax, key in zip(axes, ("loss", "acc")):
            ax.plot(ep, _num(rows, f"train_{key}"), color=color, linewidth=2, label=f"{name} latih")
            ax.plot(ep, _num(rows, f"val_{key}"), color=color, linewidth=2, linestyle=(0, (4, 2)),
                    label=f"{name} validasi internal")
    for ax, ylabel in zip(axes, ("Loss", "Akurasi")):
        _style(ax)
        ax.set_xlabel("Epoch", color=TEXT, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    axes[1].legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="lower right")
    fig.suptitle(title, color=TEXT, fontsize=10)
    return _save(fig, out)


def plot_ablation(rows: list[dict], reading: dict, out: str | Path) -> str:
    """Grafik garis per faktor (ABL-10). Pita abu-abu = titik dasar ± batas bermakna (ABL-09)."""
    factors = [f for f in FACTOR_LABEL if any(r["factor"] == f for r in rows)]
    fig, axes = plt.subplots(2, len(factors), figsize=(3.6 * len(factors), 5.6), squeeze=False,
                             constrained_layout=True)
    thr = reading["threshold"]
    for j, f in enumerate(factors):
        fr = sorted((r for r in rows if r["factor"] == f), key=lambda r: r["value"])
        xs = list(range(len(fr)))
        base = next(r for r in fr if r["is_base"])
        for i, (key, ylabel) in enumerate((("val_acc_last", "Akurasi validasi internal"),
                                           ("t_epoch_mean_s", "Waktu per epoch (detik)"))):
            ax = axes[i][j]
            _style(ax)
            ys = [r[key] for r in fr]
            if key == "val_acc_last":
                ax.axhspan(base[key] - thr, base[key] + thr, color=BAND, zorder=0,
                           label="dasar ± 2 × sd" if j == 0 else None)
            ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
            bx = fr.index(base)
            ax.plot([bx], [base[key]], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=TEXT, markeredgewidth=1.5, zorder=4, label="titik dasar" if j == 0 else None)
            for x, y, r in zip(xs, ys, fr):
                txt = f"{r['val_correct_last']}/947" if key == "val_acc_last" else f"{y:.1f}".replace(".", ",")
                ax.annotate(txt, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7,
                            color=TEXT2)
            ax.set_xticks(xs, [str(r["value"]).replace(".", ",") for r in fr])
            ax.set_xlim(-0.4, len(fr) - 0.6)
            if key == "t_epoch_mean_s":
                ax.set_ylim(0, max(ys) * 1.2)
                ax.set_xlabel(FACTOR_LABEL[f], color=TEXT, fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    axes[0][0].legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="lower left")
    fig.suptitle("Ablasi hyperparameter: satu faktor per waktu, akurasi validasi internal epoch terakhir",
                 color=TEXT, fontsize=10)
    return _save(fig, out)


def plot_confusion(cm: list[list[int]], class_names: list[str], title: str, out: str | Path) -> str:
    """Heatmap jumlah. Teks sel gelap atau terang mengikuti kepekatan sel supaya tetap terbaca."""
    n = len(class_names)
    if len(cm) != n or any(len(r) != n for r in cm):
        raise ValueError("ukuran confusion matrix tidak sama dengan jumlah kelas")
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    vmax = max(max(r) for r in cm)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=vmax)
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                    color=SURFACE if v > 0.55 * vmax else TEXT)
    ax.set_xticks(range(n), class_names, rotation=45, ha="right", fontsize=7, color=TEXT)
    ax.set_yticks(range(n), class_names, fontsize=7, color=TEXT)
    ax.set_xlabel("Prediksi", color=TEXT, fontsize=9)
    ax.set_ylabel("Label", color=TEXT, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    cb.outline.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=10)
    return _save(fig, out)
