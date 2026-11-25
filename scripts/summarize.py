"""Ringkasan hasil lintas run (RENCANA_IMPLEMENTASI 4.8.5, Tahap 6, Tahap 7).

Tahap 6: final_metrics.json dari eval_val.json dan run_summary.json ketiga model akhir. Top-1, F1-macro, dan
akurasi validasi internal epoch terakhir sebagai rata-rata ± simpangan baku sampel 3 seed, ditambah confusion
matrix per seed dan jumlahnya. Ringkasan ablasi menyusul di Tahap 7.

Pemakaian (Colab):
    python scripts/summarize.py --runs-dir /content/drive/MyDrive/imagenette_rx/runs \
        --lr-selection .../results/lr_selection.json --out .../results/final_metrics.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rxnet.ablation import RUN_PLAN
from rxnet.common.io import read_json, sha256_file, write_json
from rxnet.evaluation import EVAL_FILE, summarize_final


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ringkasan hasil")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--lr-selection", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    sel = read_json(a.lr_selection)
    if sel.get("ok") is not True or sel.get("lr_star") is None:
        print("lr_selection.json belum lulus")
        return 1
    run_ids = [sel["seed0_run_id"]] + [r["run_id"] for r in RUN_PLAN if r["stage"] == "final"]
    evals, summaries, sources = [], [], {}
    for rid in run_ids:
        d = Path(a.runs_dir) / rid
        missing = [n for n in (EVAL_FILE, "run_summary.json") if not (d / n).exists()]
        if missing:
            print(f"{rid}: berkas belum ada {missing}")
            return 1
        evals.append(read_json(d / EVAL_FILE))
        summaries.append(read_json(d / "run_summary.json"))
        sources[rid] = {n: sha256_file(d / n) for n in (EVAL_FILE, "run_summary.json")}
    try:
        result = summarize_final(evals, summaries, sel["lr_star"])
    except ValueError as e:
        print("ringkasan gagal:", e)
        return 1
    result["sources_sha256"] = sources
    write_json(a.out, result)
    t, f = result["top1"], result["f1_macro"]
    v = result["val_internal_acc_last"]
    print(f"lr* {result['lr_star']}, run {result['run_ids']}")
    print(f"top1 val/ {t['mean']:.4f} ± {t['sd']:.4f} {t['values']}")
    print(f"f1_macro val/ {f['mean']:.4f} ± {f['sd']:.4f} {f['values']}")
    print(f"akurasi validasi internal epoch terakhir {v['mean']:.4f} ± {v['sd']:.4f} {v['values']}")
    print(f"hasil ditulis ke {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
