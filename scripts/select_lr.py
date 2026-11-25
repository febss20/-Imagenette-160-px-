"""Seleksi lr* dari r01 sampai r03 (RENCANA_IMPLEMENTASI Tahap 5, PRT-01, PRT-02, N-06, R6, R10).

Cek sebelum memilih:
- setiap run berstatus selesai atau divergen, config sesuai PRT-01 (seed 0, B = 64, 30 epoch, lr kandidat),
- run selesai punya 30 baris log berurutan dengan 133 langkah per epoch, nilai epoch terakhir sama dengan
  run_summary.json, selisih lr terhadap rumus cosine di bawah 1e-12,
- weights_final.pt ada dan sha256-nya sama dengan run_summary.json (bobot dipakai ulang sebagai seed 0),
- log akses val/ masih kosong (val/ belum disentuh).
Lalu lr* dipilih dengan select_lr dan ditulis ke lr_selection.json.

Pemakaian (Colab):
    python scripts/select_lr.py --runs-dir /content/drive/MyDrive/imagenette_rx/runs \
        --val-access-log .../results/val_access_log.jsonl --out .../results/lr_selection.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rxnet.ablation import RUN_PLAN, check_run, count_lines, select_lr
from rxnet.common.io import read_json, write_json

LR_RUNS = [r for r in RUN_PLAN if r["stage"] == "lr_search"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Seleksi lr*")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--val-access-log", required=True)
    p.add_argument("--no-check-weights", action="store_true", help="hanya untuk tes tanpa berkas bobot")
    p.add_argument("--out")
    a = p.parse_args(argv)

    summaries, checks, runs_info = [], [], {}
    for plan in LR_RUNS:
        s, c = check_run(Path(a.runs_dir) / plan["run_id"], plan, not a.no_check_weights)
        checks += c
        if s is not None:
            summaries.append(s)
            runs_info[plan["run_id"]] = {
                "commits": sorted({x.get("commit") for x in (s.get("sessions") or [])} - {None}),
                "n_resume": (s.get("time") or {}).get("n_resume"), "status": s.get("status"),
                "mean_t_epoch_s": (s.get("time") or {}).get("mean_t_epoch_s")}
    n_val = count_lines(Path(a.val_access_log))
    checks.append({"name": "log akses val/ masih kosong (R10)", "expected": 0, "actual": n_val or 0,
                   "ok": not n_val})

    selection, error = None, None
    if all(c["ok"] for c in checks):
        try:
            selection = select_lr(summaries)
        except ValueError as e:
            error = str(e)
    report = {"ok": selection is not None, "runs_dir": a.runs_dir,
              "val_access_log": {"path": a.val_access_log, "exists": n_val is not None, "lines": n_val or 0},
              **(selection or {"lr_star": None, "run_id": None}), "runs": runs_info, "error": error,
              "checks": checks}
    for c in checks:
        print(f"[{'LULUS' if c['ok'] else 'GAGAL'}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if selection:
        for c in selection["candidates"]:
            print(f"{c['run_id']} lr {c['lr']}: status {c['status']}, val_acc {c['val_acc_last']}, "
                  f"val_loss {c['val_loss_last']}")
        print(f"lr* = {selection['lr_star']} ({selection['run_id']}), aturan seri dipakai: "
              f"{selection['tie_break_used']}")
    elif error:
        print("seleksi gagal:", error)
    if a.out:
        out = Path(a.out)
        if not report["ok"] and out.exists() and read_json(out).get("ok") is True:
            # Seleksi yang sudah lulus tidak ditimpa hasil gagal, misalnya saat notebook dijalankan ulang
            # sesudah val/ dievaluasi di Tahap 6.
            print(f"{a.out} sudah berisi seleksi yang lulus dan tidak ditimpa")
        else:
            write_json(a.out, report)
            print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
