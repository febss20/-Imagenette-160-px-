"""Tabel hasil dalam Markdown untuk disalin ke Laporan (RENCANA_IMPLEMENTASI Tahap 8, PRT-05, ABL-10).

Setiap fungsi menerima isi berkas di results/ yang sudah dibaca dan mengembalikan {"title", "markdown", "sources"}.
Setiap angka di tabel berasal dari satu kunci berkas yang disebut di "sources". Angka turunan ditandai [hitungan]
dan rumusnya ditulis di catatan tabel. Angka Laporan hanya berasal dari konstanta REPORT_* di bawah, yang disalin
dari Tabel 6.6, 6.7, dan 6.8 Laporan.

Format angka mengikuti Laporan: koma desimal dan titik pemisah ribuan.
"""

from __future__ import annotations

import math

# Angka Laporan [L Tab 6.7], [L Tab 6.8], [L Tab 6.6]. Hanya untuk kolom "Laporan".
REPORT_TAB_6_7 = {"params": "23,00 juta (23.000.394)", "macs": "1,39 GMACs (skala dari paper [1]), 1,38 G hitungan langsung",
                  "mem_gb": "sekitar 3,8 GB", "epoch_min": "sekitar 0,75 menit", "total_3x30_h": "1,13 jam"}
REPORT_TAB_6_8 = {
    "resnext50_32x4d": {"label": "Dasar 32×4d", "params_m": 23.00, "gmacs": 1.39, "s_per_batch": 0.33,
                        "val_s": 1.6, "epoch_min": 0.75, "mem_gb": 3.8},
    "resnext26_32x4d": {"label": "ResNeXt-26 (cadangan)", "params_m": 13.36, "gmacs": 0.81, "s_per_batch": 0.19,
                        "val_s": 0.9, "epoch_min": 0.44, "mem_gb": 2.4},
}
REPORT_TAB_6_6_MIN = {"r01": 22.5, "r02": 22.5, "r03": 22.5, "r04": 22.5, "r05": 22.5, "r06": 11.3, "r07": 37.5,
                      "r08": 22.5, "r09": 22.5}
STAGE_LABEL = {"lr_search": "Pencarian LR (sekaligus ablasi LR)", "final": "Pelatihan akhir",
               "ablation_epoch": "Ablasi epoch", "ablation_batch": "Ablasi batch size"}
FACTOR_LABEL = {"lr": "Learning rate", "epochs": "Epoch", "batch_size": "Batch size"}


def fmt(x, nd: int = 4, sign: bool = False) -> str:
    """Angka gaya Indonesia: 0,7944, 23.000.394, 1.380.732.928. None menjadi tanda hubung."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, int) or (isinstance(x, float) and nd == 0):
        s = f"{round(x):,}".replace(",", ".")
    else:
        s = f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    if sign and x > 0:
        s = "+" + s
    return s.replace("-", "−")


def fmt_lr(x: float) -> str:
    """Learning rate dengan jumlah desimal apa adanya, seperti di Laporan: 0,01, 0,05, 0,1."""
    r = repr(float(x))
    return fmt(float(x), len(r.split(".")[1])) if "e" not in r else r.replace(".", ",")


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _block(title: str, header, rows, sources: list[str], notes: list[str] | None = None) -> dict:
    parts = [md_table(header, rows), ""]
    for n in notes or []:
        parts.append(f"Catatan: {n}")
    parts.append("Sumber: " + ", ".join(f"`{s}`" for s in sources) + ".")
    return {"title": title, "markdown": "\n".join(parts), "sources": sources}


def table_main_results(fm: dict) -> dict:
    """Top-1 dan F1-macro val/ per seed dan rata-rata ± sd (PRT-05, N-08)."""
    n = fm["n_images"]
    rows = []
    for i, (rid, seed) in enumerate(zip(fm["run_ids"], fm["seeds"])):
        t, f, v = fm["top1"]["values"][i], fm["f1_macro"]["values"][i], fm["val_internal_acc_last"]["values"][i]
        rows.append([rid, seed, f"{fmt(t)} ({fmt(round(t * n), 0)}/{fmt(n, 0)})", fmt(f), fmt(v)])
    agg = lambda k: f"{fmt(fm[k]['mean'])} ± {fmt(fm[k]['sd'])}"  # noqa: E731
    rows.append(["**Rata-rata ± sd**", "", f"**{agg('top1')}**", f"**{agg('f1_macro')}**",
                 agg("val_internal_acc_last")])
    epochs = fm["weights_epoch"] if isinstance(fm["weights_epoch"], list) else [fm["weights_epoch"]]
    if len(set(epochs)) != 1:
        raise ValueError(f"weights_epoch berbeda antar seed: {epochs}")
    return _block(
        f"Hasil evaluasi akhir pada val/ ({fmt(n, 0)} gambar, bobot epoch ke-{epochs[0]}, lr* = "
        f"{fmt_lr(fm['lr_star'])})",
        ["Run", "Seed", "Top-1 val/", "F1-macro val/", "Akurasi validasi internal epoch terakhir"], rows,
        ["results/final_metrics.json: top1, f1_macro, val_internal_acc_last, run_ids, seeds, n_images"],
        [f"sd adalah simpangan baku sampel dengan ddof = {fm['top1']['ddof']} (N-08). Jumlah benar = Top-1 × "
         f"{fmt(n, 0)} [hitungan]."])


def table_per_class(fm: dict) -> dict:
    """F1 per kelas rata-rata 3 seed, serta presisi dan recall dari jumlah confusion matrix 3 seed (N-09)."""
    cm = fm["confusion_matrix_sum"]
    rows = []
    for i, c in enumerate(fm["class_names"]):
        support, pred, tp = sum(cm[i]), sum(r[i] for r in cm), cm[i][i]
        rows.append([c, fmt(fm["per_class_f1_mean"][c]), fmt(tp / pred if pred else 0.0), fmt(tp / support),
                     fmt(support, 0)])
    return _block(
        "Metrik per kelas (3 seed)",
        ["Kelas", "F1 rata-rata 3 seed", "Presisi dari jumlah 3 seed", "Recall dari jumlah 3 seed",
         "Jumlah label (3 seed)"], rows,
        ["results/final_metrics.json: per_class_f1_mean, confusion_matrix_sum, class_names"],
        ["Presisi = diagonal / jumlah kolom dan recall = diagonal / jumlah baris pada confusion matrix jumlah 3 seed, "
         "baris = label dan kolom = prediksi [hitungan]. Nama kelas adalah nama folder Imagenette karena Laporan "
         "tidak menyebut nama lain."])


def table_runs(plan: list[dict], summaries: dict[str, dict], lr_star: float) -> dict:
    """Tabel 6.6 versi terukur: setiap run dengan waktu terukur dan akurasi validasi internal epoch terakhir."""
    rows, tot_rep, tot_meas, tot_ep = [], 0.0, 0.0, 0
    for i, p in enumerate(plan, 1):
        s = summaries[p["run_id"]]
        minutes = s["time"]["mean_t_epoch_s"] * s["epochs_done"] / 60
        tot_rep += REPORT_TAB_6_6_MIN[p["run_id"]]
        tot_meas += minutes
        tot_ep += s["epochs_done"]
        acc = s["final"]["val_acc"]
        rows.append([i, p["run_id"], STAGE_LABEL[p["stage"]], s["epochs_done"], fmt_lr(s["lr"]), s["batch_size"],
                     s["seed"], s["status"], f"{fmt(acc)} ({fmt(round(acc * 947), 0)}/947)",
                     fmt(REPORT_TAB_6_6_MIN[p["run_id"]], 1), fmt(minutes, 1)])
    rows.append(["", "", "**Total**", f"**{tot_ep}**", "", "", "", "", "", f"**{fmt(tot_rep, 1)}**",
                 f"**{fmt(tot_meas, 1)}**"])
    return _block(
        f"Run pelatihan, versi terukur dari Tabel 6.6 (lr* = {fmt_lr(lr_star)})",
        ["No", "Run", "Tahap", "Epoch", "Learning rate", "Batch size", "Seed", "Status",
         "Akurasi validasi internal epoch terakhir", "Estimasi Laporan (menit)", "Terukur (menit)"], rows,
        ["results/runs/<run_id>/run_summary.json: epochs_done, lr, batch_size, seed, status, final.val_acc, "
         "time.mean_t_epoch_s", "Tabel 6.6 Laporan untuk kolom estimasi"],
        ["Terukur = rata-rata t_epoch_s × epoch / 60, tanpa waktu simpan checkpoint, sama dengan definisi waktu per "
         "epoch Tabel 6.8 (N-11) [hitungan]. Validasi internal berisi 947 gambar."])


def table_6_7(cx: dict, fm: dict, summaries: dict[str, dict]) -> dict:
    """Tabel 6.7 versi terukur, ditambah waktu inferensi PRT-05."""
    ts = {(t["arch"], t["batch_size"]): t for t in cx["train_step"]}[("resnext50_32x4d", 64)]
    inf = cx["inference"]["resnext50_32x4d"]
    t_ep = fm["mean_t_epoch_s"]["mean"]
    total_h = sum(summaries[r]["time"]["mean_t_epoch_s"] * summaries[r]["epochs_done"] for r in fm["run_ids"]) / 3600
    rows = [
        ["Parameter", REPORT_TAB_6_7["params"], f"{fmt(cx['params_total'], 0)}"],
        ["MACs (input 1×3×128×128)", REPORT_TAB_6_7["macs"],
         f"{fmt(cx['macs_total'] / 1e9, 2)} GMACs ({fmt(cx['macs_total'], 0)}, konvensi {cx['macs_convention']})"],
        ["Memori GPU saat training (batch 64)", REPORT_TAB_6_7["mem_gb"],
         f"{fmt(ts['peak_steady_gb'], 2)} GB puncak stabil, {fmt(ts['peak_first_gb'], 2)} GB puncak langkah pertama"],
        ["Waktu per epoch", REPORT_TAB_6_7["epoch_min"],
         f"{fmt(t_ep / 60, 3)} menit ({fmt(t_ep, 2)} detik, rata-rata 3 seed)"],
        [f"Total 3 run × 30 epoch ({', '.join(fm['run_ids'])})", REPORT_TAB_6_7["total_3x30_h"],
         f"{fmt(total_h, 2)} jam"],
        ["Waktu inferensi per gambar (batch 1, tambahan PRT-05)", "tidak diestimasi di Laporan",
         f"{fmt(inf['ms_per_image_mean'], 2)} ms rata-rata, {fmt(inf['ms_per_image_median'], 2)} ms median "
         f"({inf['n_warmup']} pemanasan, {inf['n_iter']} iterasi)"],
    ]
    return _block(
        "Kompleksitas model, versi terukur dari Tabel 6.7 (Tesla T4, FP32)", ["Ukuran", "Laporan (estimasi)", "Terukur"],
        rows,
        ["results/complexity.json: params_total, macs_total, macs_convention, train_step (resnext50_32x4d B = 64), "
         "inference.resnext50_32x4d",
         "results/final_metrics.json: mean_t_epoch_s, run_ids",
         "results/runs/<run_id>/run_summary.json: time.mean_t_epoch_s, epochs_done untuk total 3 run"],
        ["Puncak stabil diukur sesudah 5 langkah pemanasan. Puncak langkah pertama memuat percobaan cudnn.benchmark.",
         "Total 3 run = jumlah rata-rata t_epoch_s × epoch / 3600 untuk tiga seed akhir [hitungan]. Laporan tidak "
         "menyebut tiga run yang mana (TEMUAN-08).",
         "GMACs terukur memakai hitungan langsung, sedangkan Laporan memakai 1,39 hasil skala (TEMUAN-01)."])


def table_6_8(cx: dict, full_epoch: dict) -> dict:
    """Tabel 6.8 versi terukur untuk model dasar dan ResNeXt-26 pada B = 64 (Tahap 4)."""
    ts = {(t["arch"], t["batch_size"]): t for t in cx["train_step"]}
    fe = {(e["arch"], e["batch_size"]): e for e in full_epoch["epochs"]}
    rows = []
    for arch, rep in REPORT_TAB_6_8.items():
        m, t, e = cx["models"][arch], ts[(arch, 64)], fe[(arch, 64)]
        rows.append([f"{rep['label']}, Laporan", fmt(rep["params_m"], 2), fmt(rep["gmacs"], 2),
                     fmt(rep["s_per_batch"], 2), fmt(rep["val_s"], 1), fmt(rep["epoch_min"], 2), fmt(rep["mem_gb"], 1)])
        rows.append([f"{rep['label']}, terukur", fmt(m["params_total"] / 1e6, 2), fmt(m["macs_total"] / 1e9, 2),
                     fmt(t["s_per_batch"], 3), fmt(e["t_val_s"], 2), fmt(e["t_epoch_s"] / 60, 3),
                     fmt(t["peak_steady_gb"], 2)])
    return _block(
        "Waktu dan memori model dasar dan model cadangan, versi terukur dari Tabel 6.8 (Tesla T4, FP32, B = 64)",
        ["Varian", "Parameter (juta)", "GMACs", "Detik per batch", "Validasi (detik)", "Menit per epoch",
         "Memori (GB)"], rows,
        ["results/complexity.json: models.<arch>.params_total, models.<arch>.macs_total, train_step (B = 64): "
         "s_per_batch, peak_steady_gb",
         "results/sanity_full_epoch_colab.json: epochs (B = 64): t_val_s, t_epoch_s"],
        ["Detik per batch diukur dengan input acak yang sudah di GPU, sedangkan menit per epoch berasal dari satu "
         "epoch penuh dengan loader asli di Tahap 4 dan tidak memuat waktu simpan checkpoint (N-11).",
         "Memori adalah puncak stabil sesudah pemanasan. Menit per epoch = t_epoch_s / 60 [hitungan]."])


def table_ablation(abl: dict) -> dict:
    """Tabel ablasi per faktor (ABL-10) dengan aturan baca ABL-09."""
    reading = {x["run_id"]: x for x in abl["reading"]["readings"]}
    rows = []
    for r in abl["rows"]:
        x = reading.get(r["run_id"]) if not r["is_base"] else None
        value = fmt_lr(r["value"]) if r["factor"] == "lr" else r["value"]
        rid = f"{r['run_id']} (dasar)" if r["is_base"] else r["run_id"]
        acc = "-" if r["val_acc_last"] is None else f"{fmt(r['val_acc_last'])} ({r['val_correct_last']}/947)"
        rows.append([FACTOR_LABEL[r["factor"]], value, rid, acc, fmt(r["val_loss_last"]), fmt(r["train_acc_last"]),
                     "" if x is None else f"{fmt(x['diff_correct'], 0, sign=True)} gambar",
                     "" if x is None else fmt(x["ratio_to_sd"], 2, sign=True),
                     "" if x is None else ("ya" if x["bermakna"] else "tidak"),
                     fmt(r["t_epoch_mean_s"], 2), fmt(r["gpu_mem_peak_mb"], 0)])
    sd, k = abl["reading"]["sd"], abl["reading"]["k"]
    order = abl["reading"]["order_by_val_acc"]
    order_txt = ", ".join(f"{FACTOR_LABEL[f].lower()} {' > '.join(fmt_lr(v) if f == 'lr' else str(v) for v in vs)}"
                          for f, vs in order.items())
    return _block(
        f"Hasil ablasi hyperparameter (titik dasar {abl['base_run_id']}, akurasi validasi internal epoch terakhir)",
        ["Faktor", "Nilai", "Run", "Akurasi validasi internal", "Loss validasi internal", "Akurasi latih",
         "Selisih terhadap dasar", "Rasio terhadap sd", "Bermakna", "Rata-rata t_epoch_s", "Memori puncak epoch 2+ (MB)"],
        rows,
        ["results/ablation.json: rows, reading (diff_correct, ratio_to_sd, bermakna, sd, k), base_run_id",
         "results/ablation.csv berisi baris yang sama"],
        [f"Bermakna bila |selisih| > {fmt(k, 0)} × sd = {fmt(k, 0)} × {fmt(sd, 6)} = {fmt(k * sd, 4)}, atau sekitar "
         f"{fmt(k * sd * 947, 0)} gambar (ABL-09, TEMUAN-07) [hitungan]. sd adalah sd akurasi validasi internal 3 run "
         "dasar.",
         f"Urutan nilai menurut akurasi (C4): {order_txt}.",
         "Memori puncak epoch 1 memuat percobaan cudnn.benchmark dan tidak dipakai di tabel ini."])
