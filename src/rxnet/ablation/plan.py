"""Rencana 9 run dan keputusan kontingensi (RENCANA_IMPLEMENTASI 4.6, Bagian 6, Tahap 4, ABL-06 sampai ABL-08).

RUN_PLAN mengikuti Tabel 6.6 dengan urutan eksekusi Bagian 6. lr* masih berupa simbol "LR_STAR".
Sesi A, B, C adalah KEPUTUSAN Bagian 6 (A = seleksi lr, B = seed tambahan dan ablasi epoch, C = ablasi batch).

Aturan keputusan Tahap 4: proyeksi = jumlah (epoch run x menit per epoch terukur pada arsitektur dan batch run itu).
Pilihan diperiksa berurutan: rencana penuh, tanpa ablasi batch, lalu ResNeXt-26 untuk r01 sampai r07 [L 6.6].
Pilihan pertama yang muat dalam anggaran dipakai.
"""

from __future__ import annotations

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
