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

from rxnet.ablation import RUN_PLAN, select_lr, steps_per_epoch
from rxnet.common.io import read_csv_rows, read_json, sha256_file, write_json

LR_RUNS = [r for r in RUN_PLAN if r["stage"] == "lr_search"]


def count_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def check_run(run_dir: Path, plan: dict, check_weights: bool) -> tuple[dict | None, list[dict]]:
    rid = plan["run_id"]
    checks: list[dict] = []

    def add(name, expected, actual, ok):
        checks.append({"name": f"{rid}: {name}", "expected": expected, "actual": actual, "ok": bool(ok)})

    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        add("run_summary.json ada", True, False, False)
        return None, checks
    s = read_json(summary_path)
    cfg = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    add("status final", "selesai atau divergen", s.get("status"), s.get("status") in ("selesai", "divergen"))
    want = {"lr": plan["lr"], "seed": plan["seed"], "batch_size": plan["batch_size"], "epochs": plan["epochs"]}
    got = {k: cfg.get(k) for k in want}
    add("config sesuai PRT-01", want, got, got == want)
    add("config_sha256 summary sama dengan config", cfg.get("config_sha256"), s.get("config_sha256"),
        cfg.get("config_sha256") == s.get("config_sha256"))
    sessions = s.get("sessions") or [{"commit": (s.get("git") or {}).get("commit"),
                                      "clean": (s.get("git") or {}).get("clean")}]
    add("working tree bersih di setiap sesi run (R14)", True, [x.get("clean") for x in sessions],
        all(x.get("clean") is True for x in sessions))

    if s.get("status") == "selesai":
        rows = read_csv_rows(run_dir / "epoch_log.csv")
        epochs = [int(r["epoch"]) for r in rows]
        expected_epochs = list(range(1, plan["epochs"] + 1))
        add("baris log berurutan tanpa ganda", f"epoch 1 sampai {plan['epochs']}",
            f"{len(epochs)} baris, epoch {epochs[:1]} sampai {epochs[-1:]}", epochs == expected_epochs)
        spe = steps_per_epoch(plan["batch_size"])
        steps = sorted({int(r["train_steps"]) for r in rows})
        add("langkah latih per epoch", [spe], steps, steps == [spe])
        last = rows[-1] if rows else {}
        same = bool(rows) and float(last["val_acc"]) == s["final"]["val_acc"] and \
            float(last["val_loss"]) == s["final"]["val_loss"]
        add("epoch terakhir log sama dengan run_summary", s["final"], {"val_acc": last.get("val_acc"),
            "val_loss": last.get("val_loss")}, same)
        add("selisih lr terhadap rumus cosine", "< 1e-12", s.get("lr_max_abs_diff"),
            s.get("lr_max_abs_diff") is not None and s["lr_max_abs_diff"] < 1e-12)
        weights = run_dir / "weights_final.pt"
        if check_weights:
            sha = sha256_file(weights) if weights.exists() else None
            add("weights_final.pt ada dan sha256 cocok (PRT-02)", s.get("weights_sha256"), sha,
                sha is not None and sha == s.get("weights_sha256"))
    return s, checks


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
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
