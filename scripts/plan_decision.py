"""Proyeksi waktu 9 run dan keputusan kontingensi (RENCANA_IMPLEMENTASI Tahap 4, Bagian 6, ABL-07, ABL-08, R12).

Menit per epoch diambil dari hasil `sanity_50batch.py --full-epoch`: (t_epoch_s + t_ckpt_save_s) / 60 untuk setiap
pasangan arsitektur dan batch. Proyeksi dengan angka Laporan (0,75 menit dan 0,44 menit) ikut ditulis sebagai pembanding.
Anggaran menit diisi pemilik repo dari sisa kuota Colab yang terlihat (KEPUTUSAN Tahap 4). Tanpa anggaran, status
"menunggu_anggaran" dan semua proyeksi tetap ditulis.

Pemakaian:
    python scripts/plan_decision.py --epoch-times results/sanity_full_epoch_colab.json --budget-min 240 \
        --out results/plan_decision.json
"""

from __future__ import annotations

import argparse
import sys

from rxnet.ablation import REPORT_EPOCH_MINUTES, decide_plan
from rxnet.ablation.plan import key
from rxnet.common.io import read_json, write_json


def measured_minutes(full_epoch_report: dict) -> tuple[dict[str, float], list[str]]:
    minutes, oom = {}, []
    for e in full_epoch_report["epochs"]:
        k = key(e["arch"], e["batch_size"])
        if e.get("oom"):
            oom.append(k)
        else:
            minutes[k] = e["minutes_per_epoch_with_ckpt"]
    return minutes, oom


def fmt(v, nd=1) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Keputusan kontingensi Tahap 4")
    p.add_argument("--epoch-times", required=True, help="JSON dari sanity_50batch.py --full-epoch")
    p.add_argument("--budget-min", type=float, default=None, help="anggaran menit GPU yang tersedia")
    p.add_argument("--budget-note", default=None, help="asal angka anggaran, misalnya sisa unit komputasi Colab")
    p.add_argument("--out")
    a = p.parse_args(argv)

    src = read_json(a.epoch_times)
    minutes, oom = measured_minutes(src)
    measured = decide_plan(minutes, a.budget_min)
    report_based = decide_plan(REPORT_EPOCH_MINUTES, a.budget_min)
    notes = []
    if oom:
        notes.append(f"OOM pada {', '.join(oom)}. Pilihan yang memuat konfigurasi itu tidak punya proyeksi. "
                     "Sesuai R7 run itu dicatat gagal, keputusan ditinjau manual.")
    out = {
        "source": a.epoch_times,
        "source_commit": src.get("commit"),
        "source_gpu": src.get("gpu"),
        "minutes_per_epoch_definition": "(t_epoch_s + t_ckpt_save_s) / 60 dari satu epoch penuh",
        "minutes_per_epoch_measured": minutes,
        "minutes_per_epoch_report": REPORT_EPOCH_MINUTES,
        "oom": oom,
        "budget_minutes": a.budget_min,
        "budget_note": a.budget_note,
        "status": measured["status"],
        "decision": measured["decision"],
        "measured": measured,
        "report_based": report_based,
        "notes": notes,
    }
    print("menit per epoch terukur:", {k: round(v, 3) for k, v in minutes.items()})
    for o_m, o_r in zip(measured["options"], report_based["options"]):
        print(f"{o_m['name']}: {o_m['epochs']} epoch, terukur {fmt(o_m['minutes'])} menit "
              f"({fmt(o_m['hours'], 2)} jam), Laporan {fmt(o_r['minutes'])} menit, muat {o_m['fits']}")
        print("   per sesi:", {s: fmt(v) for s, v in o_m["sessions"].items()})
    print(f"status {out['status']}, keputusan {out['decision']}")
    for n in notes:
        print("catatan:", n)
    if a.out:
        write_json(a.out, out)
        print(f"hasil ditulis ke {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
