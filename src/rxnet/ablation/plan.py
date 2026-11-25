"""Rencana 9 run dan keputusan kontingensi (RENCANA_IMPLEMENTASI 4.6, Bagian 6, Tahap 4, ABL-06 sampai ABL-08).

RUN_PLAN mengikuti Tabel 6.6 dengan urutan eksekusi Bagian 6. lr* masih berupa simbol "LR_STAR".
Sesi A, B, C adalah KEPUTUSAN Bagian 6 (A = seleksi lr, B = seed tambahan dan ablasi epoch, C = ablasi batch).

Aturan keputusan Tahap 4: proyeksi = jumlah (epoch run x menit per epoch terukur pada arsitektur dan batch run itu).
Pilihan diperiksa berurutan: rencana penuh, tanpa ablasi batch, lalu ResNeXt-26 untuk r01 sampai r07 [L 6.6].
Pilihan pertama yang muat dalam anggaran dipakai.

Tahap 5 menambah make_run_configs (configs/runs/rNN.json dari base.json) dan select_lr (PRT-01, N-06, R6).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

N_TRAIN = 8522
LR_STAR = "LR_STAR"
BASE_ARCH = "resnext50_32x4d"
CONTINGENCY_ARCH = "resnext26_32x4d"

RUN_PLAN: list[dict] = [
    {"run_id": "r01", "stage": "lr_search", "lr": 0.01, "epochs": 30, "batch_size": 64, "seed": 0, "session": "A"},
    {"run_id": "r02", "stage": "lr_search", "lr": 0.05, "epochs": 30, "batch_size": 64, "seed": 0, "session": "A"},
    {"run_id": "r03", "stage": "lr_search", "lr": 0.1, "epochs": 30, "batch_size": 64, "seed": 0, "session": "A"},
    {"run_id": "r04", "stage": "final", "lr": LR_STAR, "epochs": 30, "batch_size": 64, "seed": 1, "session": "B"},
    {"run_id": "r05", "stage": "final", "lr": LR_STAR, "epochs": 30, "batch_size": 64, "seed": 2, "session": "B"},
    {"run_id": "r06", "stage": "ablation_epoch", "lr": LR_STAR, "epochs": 15, "batch_size": 64, "seed": 0,
     "session": "B"},
    {"run_id": "r07", "stage": "ablation_epoch", "lr": LR_STAR, "epochs": 50, "batch_size": 64, "seed": 0,
     "session": "B"},
    {"run_id": "r08", "stage": "ablation_batch", "lr": LR_STAR, "epochs": 30, "batch_size": 32, "seed": 0,
     "session": "C"},
    {"run_id": "r09", "stage": "ablation_batch", "lr": LR_STAR, "epochs": 30, "batch_size": 128, "seed": 0,
     "session": "C"},
]

_ALL = tuple(r["run_id"] for r in RUN_PLAN)
_NO_BATCH = tuple(r["run_id"] for r in RUN_PLAN if r["stage"] != "ablation_batch")

PLAN_OPTIONS: list[dict] = [
    {"name": "penuh", "arch": BASE_ARCH, "runs": _ALL,
     "keterangan": "9 run ResNeXt-50 sesuai Tabel 6.6"},
    {"name": "tanpa_ablasi_batch", "arch": BASE_ARCH, "runs": _NO_BATCH,
     "keterangan": "kontingensi langkah 1 [L 6.6]: r08 dan r09 dibuang"},
    {"name": "resnext26", "arch": CONTINGENCY_ARCH, "runs": _NO_BATCH,
     "keterangan": "kontingensi langkah 2 [L 6.6]: r01 sampai r07 dengan ResNeXt-26, dicatat di Tabel 6.3"},
]

# Menit per epoch menurut Laporan: 0,75 untuk ResNeXt-50 di semua batch (KOM-04, KOM-05) dan 0,44 untuk ResNeXt-26.
REPORT_EPOCH_MINUTES = {f"{BASE_ARCH}:32": 0.75, f"{BASE_ARCH}:64": 0.75, f"{BASE_ARCH}:128": 0.75,
                        f"{CONTINGENCY_ARCH}:64": 0.44}


def steps_per_epoch(batch_size: int, n_train: int = N_TRAIN) -> int:
    return n_train // batch_size


def key(arch: str, batch_size: int) -> str:
    return f"{arch}:{batch_size}"


def project(option: dict, epoch_minutes: dict[str, float]) -> dict:
    """Proyeksi waktu satu pilihan rencana. epoch_minutes memakai kunci "arch:B"."""
    rows, cum, missing = [], 0.0, []
    for run in RUN_PLAN:
        if run["run_id"] not in option["runs"]:
            continue
        k = key(option["arch"], run["batch_size"])
        m = epoch_minutes.get(k)
        if m is None:
            missing.append(k)
        minutes = None if m is None else run["epochs"] * m
        if minutes is not None:
            cum += minutes
        spe = steps_per_epoch(run["batch_size"])
        rows.append({**run, "arch": option["arch"], "steps_per_epoch": spe, "total_steps": spe * run["epochs"],
                     "minutes_per_epoch": m, "minutes": minutes,
                     "cumulative_minutes": None if missing else cum})
    complete = not missing
    sessions: dict[str, float | None] = {}
    for r in rows:
        prev = sessions.get(r["session"], 0.0)
        sessions[r["session"]] = None if (prev is None or r["minutes"] is None) else prev + r["minutes"]
    total = cum if complete else None
    return {"name": option["name"], "arch": option["arch"], "keterangan": option["keterangan"],
            "runs": list(option["runs"]), "epochs": sum(r["epochs"] for r in rows),
            "total_steps": sum(r["total_steps"] for r in rows),
            "minutes": total, "hours": None if total is None else total / 60,
            "sessions": sessions, "missing": sorted(set(missing)), "rows": rows}


def decide_plan(epoch_minutes: dict[str, float], budget_minutes: float | None) -> dict:
    """Pilih rencana pertama yang muat. Tanpa anggaran, status 'menunggu_anggaran' dan semua proyeksi tetap ditulis."""
    options = [project(o, epoch_minutes) for o in PLAN_OPTIONS]
    for o in options:
        o["fits"] = None if budget_minutes is None or o["minutes"] is None else o["minutes"] <= budget_minutes
    if budget_minutes is None:
        status, decision = "menunggu_anggaran", None
    else:
        chosen = next((o for o in options if o["fits"]), None)
        status = "diputuskan" if chosen else "tidak_muat"
        decision = chosen["name"] if chosen else None
    return {
        "rule": "proyeksi = jumlah (epoch run x menit per epoch terukur pada arsitektur dan batch run itu). "
                "Urutan pilihan: penuh, tanpa_ablasi_batch, resnext26. Pilihan pertama yang muat dipakai (ABL-07, ABL-08).",
        "budget_minutes": budget_minutes, "status": status, "decision": decision, "options": options,
    }


DEFAULT_RUNS_ROOT = "/content/drive/MyDrive/imagenette_rx/runs"


def run_config(run: dict, base_cfg: dict, lr: float, runs_root: str = DEFAULT_RUNS_ROOT) -> dict:
    """Config satu run: base.json (Tabel 6.4) dengan nilai per run dari RUN_PLAN. T_max selalu sama dengan epoch."""
    cfg = {k: copy.deepcopy(v) for k, v in base_cfg.items() if not k.startswith("_")}
    cfg.update({"run_id": run["run_id"], "stage": run["stage"], "lr": lr, "epochs": run["epochs"],
                "batch_size": run["batch_size"], "seed": run["seed"],
                "out_dir": f"{runs_root.rstrip('/')}/{run['run_id']}"})
    cfg["scheduler"]["t_max"] = run["epochs"]
    return cfg


def make_run_configs(lr_star: float | None, base_cfg: dict, out_dir: str,
                     runs_root: str = DEFAULT_RUNS_ROOT) -> list[str]:
    """Tulis configs/runs/rNN.json. Tanpa lr_star hanya r01 sampai r03 yang ditulis.

    Berkas yang sudah ada tidak boleh berubah isi. Bila berbeda, ValueError supaya config run resmi tidak
    tertimpa diam-diam.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for run in RUN_PLAN:
        lr = run["lr"]
        if lr == LR_STAR:
            if lr_star is None:
                continue
            lr = float(lr_star)
        cfg = run_config(run, base_cfg, lr, runs_root)
        text = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"
        path = out / f"{run['run_id']}.json"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{path} sudah ada dengan isi berbeda. Hapus manual bila memang harus diganti")
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        written.append(str(path))
    return written


LR_RULE = ("lr* = kandidat dengan akurasi validasi internal tertinggi pada epoch terakhir (PRT-01). "
           "Bila seri, pilih loss validasi internal epoch terakhir yang lebih kecil, lalu lr yang lebih kecil (N-06). "
           "Run divergen tidak ikut seleksi (R6).")


def select_lr(summaries: list[dict]) -> dict:
    """Pilih lr* dari run_summary.json r01 sampai r03. Semua run harus berstatus selesai atau divergen."""
    if not summaries:
        raise ValueError("tidak ada ringkasan run")
    pending = [s["run_id"] for s in summaries if s.get("status") not in ("selesai", "divergen")]
    if pending:
        raise ValueError(f"run belum selesai: {pending}")
    candidates = []
    for s in summaries:
        complete = s["status"] == "selesai" and s.get("epochs_done") == s.get("epochs")
        candidates.append({"run_id": s["run_id"], "lr": s["lr"], "seed": s.get("seed"), "status": s["status"],
                           "epochs_done": s.get("epochs_done"), "epochs": s.get("epochs"),
                           "val_acc_last": s["final"]["val_acc"] if complete else None,
                           "val_loss_last": s["final"]["val_loss"] if complete else None,
                           "weights_sha256": s.get("weights_sha256"), "eligible": complete})
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        raise ValueError("semua kandidat divergen atau tidak lengkap, lr* tidak bisa dipilih")
    best_acc = max(c["val_acc_last"] for c in eligible)
    tied = [c for c in eligible if c["val_acc_last"] == best_acc]
    tie_break = None
    if len(tied) > 1:
        tie_break = "val_loss"
        best_loss = min(c["val_loss_last"] for c in tied)
        tied = [c for c in tied if c["val_loss_last"] == best_loss]
        if len(tied) > 1:
            tie_break = "lr"
            tied = [min(tied, key=lambda c: c["lr"])]
    chosen = tied[0]
    return {"rule": LR_RULE, "candidates": candidates, "tie_break_used": tie_break,
            "excluded": [c["run_id"] for c in candidates if not c["eligible"]],
            "lr_star": chosen["lr"], "run_id": chosen["run_id"], "seed0_run_id": chosen["run_id"],
            "val_acc_last": chosen["val_acc_last"], "val_loss_last": chosen["val_loss_last"]}
