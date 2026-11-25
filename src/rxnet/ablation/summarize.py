"""Tabel ablasi dan aturan bacanya (RENCANA_IMPLEMENTASI 4.6, 4.8.5, Tahap 7, ABL-01 sampai ABL-10, TEMUAN-07).

Satu faktor per waktu (ABL-01). Titik dasar adalah run dengan lr*, 30 epoch, B = 64, seed 0, yaitu run lr* seed 0
dari seleksi (Tahap 5). Titik dasar dipakai bersama oleh ketiga faktor, jadi setiap faktor punya 3 baris.
Pembanding adalah akurasi validasi internal epoch terakhir (ABL-05). val/ tidak pernah dibaca di sini.

Aturan baca ABL-09 memakai sd akurasi validasi internal 3 run dasar (TEMUAN-07). Selisih ditulis bersama
rasionya terhadap sd, dan ditandai bermakna bila |selisih| > K_SD x sd.
"""

from __future__ import annotations

from pathlib import Path

from rxnet.ablation.plan import N_TRAIN
from rxnet.common.io import read_csv_rows, read_json

N_VAL_INTERNAL = 947  # 9469 gambar train/ dikurangi 8522 data latih (split 90:10)
BASE_POINT = {"epochs": 30, "batch_size": 64, "seed": 0}
FACTORS = ("lr", "epochs", "batch_size")
CSV_COLUMNS = ["factor", "value", "run_id", "is_base", "val_acc_last", "val_loss_last", "train_acc_last",
               "t_epoch_mean_s", "gpu_mem_peak_mb"]
K_SD = 2.0


def run_record(run_dir: str | Path) -> dict:
    """Ringkasan satu folder run dari config.json, run_summary.json, dan epoch_log.csv.

    gpu_mem_peak_mb adalah puncak epoch 2 sampai terakhir, karena puncak epoch 1 memuat percobaan
    cudnn.benchmark. Puncak epoch 1 dicatat terpisah.
    """
    run_dir = Path(run_dir)
    cfg = read_json(run_dir / "config.json")
    s = read_json(run_dir / "run_summary.json")
    rows = read_csv_rows(run_dir / "epoch_log.csv")
    done = s.get("status") == "selesai"
    mems = [float(r["gpu_mem_peak_mb"]) for r in rows if r.get("gpu_mem_peak_mb") not in (None, "")]
    t_epochs = [float(r["t_epoch_s"]) for r in rows]
    acc = s["final"]["val_acc"] if done else None
    return {
        "run_id": s["run_id"], "status": s.get("status"),
        "lr": cfg["lr"], "epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "seed": cfg["seed"],
        "epochs_done": s.get("epochs_done"),
        "val_acc_last": acc,
        "val_correct_last": None if acc is None else round(acc * N_VAL_INTERNAL),
        "val_loss_last": s["final"]["val_loss"] if done else None,
        "train_acc_last": s["final"]["train_acc"] if done else None,
        "t_epoch_mean_s": sum(t_epochs) / len(t_epochs) if t_epochs else None,
        "gpu_mem_peak_mb": (max(mems[1:]) if len(mems) > 1 else (mems[0] if mems else None)),
        "gpu_mem_peak_epoch1_mb": mems[0] if mems else None,
        "train_steps_per_epoch": N_TRAIN // cfg["batch_size"],
    }


def _factor_of(rec: dict, base: dict) -> str:
    if rec["seed"] != base["seed"]:
        raise ValueError(f"{rec['run_id']}: seed {rec['seed']} bukan run ablasi (seed dasar {base['seed']})")
    diff = [f for f in FACTORS if rec[f] != base[f]]
    if len(diff) != 1:
        raise ValueError(f"{rec['run_id']}: berbeda di {diff or 'tidak ada faktor'}, ablasi harus satu faktor")
    return diff[0]


def summarize_ablation(run_dirs: list[str | Path], lr_star: float) -> list[dict]:
    """Baris ablation.csv. Tepat satu run harus berada di titik dasar (lr*, 30 epoch, B = 64, seed 0).

    Urutan baris: faktor lr, epochs, batch_size. Di dalam faktor, nilai naik. Faktor tanpa run ablasi tidak ditulis.
    """
    recs = [run_record(d) for d in run_dirs]
    base_point = {**BASE_POINT, "lr": lr_star}
    bases = [r for r in recs if all(r[k] == v for k, v in base_point.items())]
    if len(bases) != 1:
        raise ValueError(f"titik dasar harus tepat satu run, ditemukan {[r['run_id'] for r in bases]}")
    base = bases[0]
    by_factor: dict[str, list[dict]] = {f: [] for f in FACTORS}
    for r in recs:
        if r is not base:
            by_factor[_factor_of(r, base)].append(r)
    out = []
    for f in FACTORS:
        if not by_factor[f]:
            continue
        values = [r[f] for r in by_factor[f]]
        if len(set(values)) != len(values):
            raise ValueError(f"faktor {f}: nilai ganda {values}")
        for r in sorted([base, *by_factor[f]], key=lambda r: r[f]):
            out.append({"factor": f, "value": r[f], "is_base": r is base, **r})
    return out


def read_ablation(rows: list[dict], sd: float, k: float = K_SD) -> dict:
    """Aturan baca ABL-09 per baris non-dasar, dan urutan nilai per faktor menurut akurasi (C4)."""
    if not sd or sd <= 0:
        raise ValueError("sd dasar harus positif")
    readings, order = [], {}
    for f in FACTORS:
        frows = [r for r in rows if r["factor"] == f]
        if not frows:
            continue
        base = next(r for r in frows if r["is_base"])
        for r in frows:
            if r["is_base"]:
                continue
            if r["val_acc_last"] is None or base["val_acc_last"] is None:
                readings.append({"factor": f, "value": r["value"], "run_id": r["run_id"], "status": r["status"],
                                 "diff": None, "diff_correct": None, "ratio_to_sd": None, "bermakna": None})
                continue
            d = r["val_acc_last"] - base["val_acc_last"]
            readings.append({
                "factor": f, "value": r["value"], "run_id": r["run_id"], "status": r["status"],
                "diff": d, "diff_correct": r["val_correct_last"] - base["val_correct_last"],
                "ratio_to_sd": d / sd, "bermakna": abs(d) > k * sd,
                "t_epoch_ratio_to_base": (r["t_epoch_mean_s"] / base["t_epoch_mean_s"]
                                          if r["t_epoch_mean_s"] and base["t_epoch_mean_s"] else None)})
        ranked = sorted((r for r in frows if r["val_acc_last"] is not None),
                        key=lambda r: (-r["val_acc_last"], r["value"]))
        order[f] = [r["value"] for r in ranked]
    return {"rule": f"bermakna bila |selisih akurasi validasi internal terhadap titik dasar| > {k:g} x sd "
                    "akurasi validasi internal 3 run dasar (ABL-09, TEMUAN-07)",
            "sd": sd, "k": k, "threshold": k * sd, "readings": readings, "order_by_val_acc": order}
