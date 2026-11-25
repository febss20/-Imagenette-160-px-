"""Evaluasi akhir val/ untuk tiga model akhir (RENCANA_IMPLEMENTASI Tahap 6, PRT-02, PRT-04, R10, R14).

Model akhir: run lr* seed 0 (seed0_run_id di lr_selection.json), r04 (seed 1), dan r05 (seed 2).
Semua cek di bawah dijalankan sebelum val/ disentuh. Bila satu cek gagal, val/ tidak dibaca sama sekali.
- lr_selection.json lulus dan berisi lr*,
- working tree repo bersih (R14),
- setiap run selesai 30 epoch dengan lr*, seed, B = 64 sesuai Bagian 6, log lengkap, sha256 bobot cocok,
- bobot run seed 0 sama dengan bobot kandidat terpilih di lr_selection.json (PRT-02),
- log akses val/ hanya memuat run akhir, paling banyak satu baris per run.
Sesudah evaluasi, log akses harus berisi tepat 3 baris untuk ketiga run tersebut.

Pemakaian (Colab):
    python scripts/evaluate_final.py --runs-dir /content/drive/MyDrive/imagenette_rx/runs \
        --lr-selection .../results/lr_selection.json --data-root /content/data/imagenette2-160 \
        --val-access-log .../results/val_access_log.jsonl --repo-dir /content/repo --out .../results/eval_final.json
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
from pathlib import Path

from rxnet.ablation import RUN_PLAN, check_run
from rxnet.common.env import git_info
from rxnet.common.io import read_json, write_json
from rxnet.evaluation import EVAL_FILE, VAL_N_IMAGES, evaluate_final, read_access_log


def final_plan(seed0_run_id: str) -> list[dict]:
    seed0 = next(r for r in RUN_PLAN if r["run_id"] == seed0_run_id)
    return [seed0] + [r for r in RUN_PLAN if r["stage"] == "final"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluasi akhir val/")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--lr-selection", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--val-access-log", required=True)
    p.add_argument("--repo-dir", default=".")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--device")
    p.add_argument("--expected-n", type=int, default=VAL_N_IMAGES, help="hanya diubah untuk tes data sintetis")
    p.add_argument("--allow-dirty", action="store_true", help="hanya untuk uji, bukan evaluasi resmi")
    p.add_argument("--out")
    a = p.parse_args(argv)

    checks: list[dict] = []

    def add(name, expected, actual, ok):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": bool(ok)})

    sel = read_json(a.lr_selection)
    lr_star = sel.get("lr_star")
    add("lr_selection.json lulus dan berisi lr*", True, {"ok": sel.get("ok"), "lr_star": lr_star},
        sel.get("ok") is True and lr_star is not None)
    repo = Path(a.repo_dir).resolve()
    git = git_info(str(repo))
    add("working tree bersih (R14)", True, git["clean"], git["clean"] is True or a.allow_dirty)

    plans = final_plan(sel["seed0_run_id"]) if lr_star is not None else []
    allowed = [r["run_id"] for r in plans]
    for plan in plans:
        _, c = check_run(Path(a.runs_dir) / plan["run_id"], plan, check_weights=True, lr=lr_star,
                         require_selesai=True)
        checks += c
    if plans:
        cand = {c["run_id"]: c for c in sel["candidates"]}
        s0 = read_json(Path(a.runs_dir) / plans[0]["run_id"] / "run_summary.json")
        add(f"{plans[0]['run_id']}: bobot sama dengan kandidat terpilih di lr_selection.json (PRT-02)",
            cand[plans[0]["run_id"]]["weights_sha256"], s0.get("weights_sha256"),
            cand[plans[0]["run_id"]]["weights_sha256"] == s0.get("weights_sha256"))
    before = read_access_log(a.val_access_log)
    count = collections.Counter(e.get("run_id") for e in before)
    add("log akses val/ sebelum evaluasi hanya memuat run akhir, paling banyak sekali per run (R10)",
        f"subset dari {allowed}", dict(count), set(count) <= set(allowed) and all(v == 1 for v in count.values()))

    ok_pre = all(c["ok"] for c in checks)
    evals, error = {}, None
    if ok_pre:
        os.chdir(repo)
        extra = {"commit": git["commit"], "clean": git["clean"]}
        try:
            for plan in plans:
                evals[plan["run_id"]] = evaluate_final(Path(a.runs_dir) / plan["run_id"], a.data_root,
                                                       a.val_access_log, expected_n=a.expected_n,
                                                       num_workers=a.num_workers, device=a.device, extra=extra)
        except (ValueError, RuntimeError) as e:
            error = str(e)

        after = read_access_log(a.val_access_log)
        ids = [e.get("run_id") for e in after]
        add("log akses val/ berisi tepat 3 baris untuk run akhir (R10)", sorted(allowed), sorted(ids),
            sorted(ids) == sorted(allowed))
        for rid, ev in evals.items():
            entry = next((e for e in after if e.get("run_id") == rid), {})
            add(f"{rid}: {EVAL_FILE} berisi n_images {a.expected_n} dan weights_epoch 30 (PRT-04)",
                {"n_images": a.expected_n, "weights_epoch": 30},
                {"n_images": ev["n_images"], "weights_epoch": ev["weights_epoch"]},
                ev["n_images"] == a.expected_n and ev["weights_epoch"] == 30)
            add(f"{rid}: sha256 bobot di log akses sama dengan {EVAL_FILE}", ev["weights_sha256"],
                entry.get("weights_sha256"), entry.get("weights_sha256") == ev["weights_sha256"])
        files = {ev["files_sha256"] for ev in evals.values()}
        add("daftar berkas val/ sama untuk ketiga model", 1, len(files), len(files) == 1)

    ok = ok_pre and error is None and all(c["ok"] for c in checks) and len(evals) == len(plans) == 3
    report = {"ok": ok, "lr_star": lr_star, "run_ids": allowed,
              "runs": {rid: {k: ev[k] for k in ("seed", "top1", "f1_macro", "loss", "correct", "n_images",
                                               "weights_epoch", "weights_sha256", "access_utc")}
                       for rid, ev in evals.items()},
              "val_access_log": {"path": a.val_access_log, "lines": len(read_access_log(a.val_access_log))},
              "git": git, "error": error, "checks": checks}
    for c in checks:
        print(f"[{'LULUS' if c['ok'] else 'GAGAL'}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if not ok_pre:
        print("cek awal gagal, val/ tidak dibaca")
    if error:
        print("evaluasi gagal:", error)
    for rid, r in report["runs"].items():
        print(f"{rid} seed {r['seed']}: top1 {r['top1']:.4f}, f1_macro {r['f1_macro']:.4f}")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
