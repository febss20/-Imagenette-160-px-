"""Ringkasan hasil lintas run (RENCANA_IMPLEMENTASI 4.8.5, Tahap 6, Tahap 7).

Tahap 6 (bawaan): final_metrics.json dari eval_val.json dan run_summary.json ketiga model akhir. Top-1, F1-macro,
dan akurasi validasi internal epoch terakhir sebagai rata-rata ± simpangan baku sampel 3 seed, ditambah confusion
matrix per seed dan jumlahnya.

Tahap 7 (--ablation): ablation.csv dan laporan ablation.json dari run seleksi lr (r01 sampai r03), ablasi epoch
(r06, r07), dan ablasi batch (r08, r09). Titik dasar adalah run lr* seed 0. val/ tidak dibaca. Cek sebelum tabel
ditulis:
- lr_selection.json lulus dan final_metrics.json cocok dengan lr* dan run akhir,
- setiap run berstatus selesai atau divergen (R6), config sesuai rencana run, log lengkap, sha256 bobot cocok,
- T_max sama dengan epoch run, dan kolom lr di epoch_log.csv sama dengan rumus cosine (ABL-03),
- langkah latih per epoch 133, 266, atau 66 sesuai B (ABL-04),
- log akses val/ tetap 3 baris untuk run akhir saja (R10).
Kode keluar 0 bila lengkap dan lulus, 1 bila ada cek gagal (tabel tidak ditulis), 2 bila ada run yang belum
selesai. Pada kode 2 tabel hanya memuat faktor yang semua run-nya sudah selesai.

Pemakaian (Colab):
    python scripts/summarize.py --runs-dir /content/drive/MyDrive/imagenette_rx/runs \
        --lr-selection .../results/lr_selection.json --out .../results/final_metrics.json
    python scripts/summarize.py --ablation --runs-dir .../runs --lr-selection .../results/lr_selection.json \
        --final-metrics .../results/final_metrics.json --val-access-log .../results/val_access_log.jsonl \
        --out-csv .../results/ablation.csv --out .../results/ablation.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rxnet.ablation import CSV_COLUMNS, K_SD, LR_STAR, RUN_PLAN, check_run, read_ablation, summarize_ablation
from rxnet.common.io import read_csv_rows, read_json, sha256_file, write_csv_rows, write_json
from rxnet.evaluation import EVAL_FILE, read_access_log, summarize_final
from rxnet.train import lr_at_epoch

ABLATION_STAGES = {"lr_search": "lr", "ablation_epoch": "epochs", "ablation_batch": "batch_size"}
RUN_FILES = ("config.json", "epoch_log.csv", "run_summary.json")


def main_final(a) -> int:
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


def ablation_plans(seed0_run_id: str) -> list[dict]:
    """Run lr (termasuk titik dasar), lalu ablasi epoch dan batch, urut RUN_PLAN."""
    plans = [r for r in RUN_PLAN if r["stage"] in ABLATION_STAGES]
    if seed0_run_id not in [r["run_id"] for r in plans if r["stage"] == "lr_search"]:
        raise ValueError(f"seed0_run_id {seed0_run_id} bukan run seleksi lr")
    return plans


def _csv_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return ""
    return repr(v) if isinstance(v, float) else v


def main_ablation(a) -> int:
    checks: list[dict] = []

    def add(name, expected, actual, ok):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": bool(ok)})

    sel = read_json(a.lr_selection)
    lr_star = sel.get("lr_star")
    add("lr_selection.json lulus dan berisi lr*", True, {"ok": sel.get("ok"), "lr_star": lr_star},
        sel.get("ok") is True and lr_star is not None)
    if lr_star is None:
        return _finish(a, checks, lr_star, None, [], [], None, None, {})
    seed0 = sel["seed0_run_id"]
    final_ids = [seed0] + [r["run_id"] for r in RUN_PLAN if r["stage"] == "final"]

    fm = read_json(a.final_metrics) if Path(a.final_metrics).exists() else {}
    vi = fm.get("val_internal_acc_last") or {}
    sd = vi.get("sd")
    add("final_metrics.json memakai lr* dan run akhir yang sama", {"lr_star": lr_star, "run_ids": final_ids},
        {"lr_star": fm.get("lr_star"), "run_ids": fm.get("run_ids")},
        fm.get("lr_star") == lr_star and fm.get("run_ids") == final_ids)
    add("sd akurasi validasi internal 3 run dasar tersedia (TEMUAN-07)", "n 3, ddof 1, sd > 0",
        {"n": vi.get("n"), "ddof": vi.get("ddof"), "sd": sd},
        vi.get("n") == 3 and vi.get("ddof") == 1 and isinstance(sd, float) and sd > 0)

    log = read_access_log(a.val_access_log)
    ids = [e.get("run_id") for e in log]
    add("log akses val/ tetap 3 baris untuk run akhir saja (R10)", sorted(final_ids), sorted(ids),
        sorted(ids) == sorted(final_ids))
    fm_sha = fm.get("weights_sha256") or {}
    add("sha256 bobot di log akses sama dengan final_metrics.json", fm_sha,
        {e.get("run_id"): e.get("weights_sha256") for e in log},
        bool(fm_sha) and all(fm_sha.get(e.get("run_id")) == e.get("weights_sha256") for e in log))

    try:
        plans = ablation_plans(seed0)
    except ValueError as e:
        add("run lr* seed 0 adalah run seleksi lr", "r01, r02, atau r03", seed0, False)
        return _finish(a, checks, lr_star, seed0, [], [], None, str(e), {})

    missing, ready, sources = [], [], {}
    for plan in plans:
        rid = plan["run_id"]
        d = Path(a.runs_dir) / rid
        lr = lr_star if plan["lr"] == LR_STAR else plan["lr"]
        status = read_json(d / "run_summary.json").get("status") if (d / "run_summary.json").exists() else None
        if status not in ("selesai", "divergen"):
            missing.append({"run_id": rid, "status": status})
            continue
        s, c = check_run(d, plan, check_weights=not a.no_check_weights, lr=lr)
        checks += c
        cfg = read_json(d / "config.json")
        t_max = cfg.get("scheduler", {}).get("t_max")
        add(f"{rid}: T_max sama dengan epoch run (ABL-03)", plan["epochs"], t_max, t_max == plan["epochs"])
        if status == "selesai":
            rows = read_csv_rows(d / "epoch_log.csv")
            try:
                diffs = [abs(float(r["lr"]) - lr_at_epoch(lr, int(r["epoch"]), int(t_max))) for r in rows]
                worst = max(diffs, default=None)
            except (TypeError, ValueError) as e:  # T_max kosong atau lebih kecil dari epoch log
                worst = f"tidak bisa dihitung: {e}"
            add(f"{rid}: kolom lr di epoch_log.csv sama dengan rumus cosine T_max {t_max} (ABL-03)", "< 1e-12",
                worst, isinstance(worst, float) and worst < 1e-12)
            mean_log = sum(float(r["t_epoch_s"]) for r in rows) / len(rows)
            mean_sum = (s.get("time") or {}).get("mean_t_epoch_s")
            add(f"{rid}: rata-rata t_epoch_s log sama dengan run_summary", mean_sum, mean_log,
                mean_sum is not None and abs(mean_log - mean_sum) < 1e-9)
        ready.append(plan)
        sources[rid] = {n: sha256_file(d / n) for n in RUN_FILES}

    ok_checks = all(c["ok"] for c in checks)
    rows, reading, error = [], None, None
    if ok_checks:
        # Faktor dengan run yang belum selesai tidak ditulis. Titik dasar selalu ikut bila sudah selesai.
        missing_ids = {m["run_id"] for m in missing}
        incomplete = {ABLATION_STAGES[p["stage"]] for p in plans if p["run_id"] in missing_ids}
        use = [] if seed0 in missing_ids else \
            [p for p in ready if p["run_id"] == seed0 or ABLATION_STAGES[p["stage"]] not in incomplete]
        try:
            if use:
                rows = summarize_ablation([Path(a.runs_dir) / p["run_id"] for p in use], lr_star)
                counts = {f: sum(1 for r in rows if r["factor"] == f) for f in ABLATION_STAGES.values()}
                done = {f: n for f, n in counts.items() if f not in incomplete}
                add("setiap faktor yang lengkap memuat 3 baris dengan titik dasar bersama", 3, done,
                    all(n == 3 for n in done.values()))
                base_ids = {r["run_id"] for r in rows if r["is_base"]}
                add("titik dasar adalah run lr* seed 0", [seed0], sorted(base_ids), base_ids == {seed0})
                reading = read_ablation(rows, sd, a.k_sd)
        except ValueError as e:
            error = str(e)
    return _finish(a, checks, lr_star, seed0, rows, missing, reading, error, sources, sd=vi)


def _finish(a, checks, lr_star, seed0, rows, missing, reading, error, sources, sd=None) -> int:
    ok_checks = all(c["ok"] for c in checks) and error is None
    complete = ok_checks and not missing
    if ok_checks and rows:
        write_csv_rows(a.out_csv, CSV_COLUMNS,
                       [{k: _csv_value(r[k]) for k in CSV_COLUMNS} for r in rows])
    report = {"ok": complete, "complete": not missing, "lr_star": lr_star, "base_run_id": seed0,
              "missing_runs": missing, "rows": rows if ok_checks else [], "reading": reading,
              "sd_source": {"file": "final_metrics.json", "key": "val_internal_acc_last", **(sd or {})},
              "csv": a.out_csv if ok_checks and rows else None, "csv_columns": CSV_COLUMNS,
              "keterangan": "Pembanding adalah akurasi validasi internal epoch terakhir (ABL-05). gpu_mem_peak_mb "
                            "adalah puncak epoch 2 sampai terakhir, puncak epoch 1 ada di gpu_mem_peak_epoch1_mb. "
                            "t_epoch_mean_s adalah rata-rata t_epoch_s di epoch_log.csv. val/ tidak dibaca.",
              "error": error, "checks": checks, "sources_sha256": sources}
    for c in checks:
        print(f"[{'LULUS' if c['ok'] else 'GAGAL'}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if error:
        print("ringkasan ablasi gagal:", error)
    for m in missing:
        print(f"{m['run_id']}: belum selesai (status {m['status']})")
    if ok_checks and rows:
        for r in rows:
            mark = " (dasar)" if r["is_base"] else ""
            acc = "-" if r["val_acc_last"] is None else f"{r['val_acc_last']:.4f} ({r['val_correct_last']}/947)"
            t = "-" if r["t_epoch_mean_s"] is None else f"{r['t_epoch_mean_s']:.2f} s"
            print(f"{r['factor']:>10} {r['value']!s:>6} {r['run_id']}{mark} ({r['status']}): val_acc {acc}, "
                  f"t_epoch {t}")
        if reading:
            print(reading["rule"], f"batas {reading['threshold']:.4f}")
            for x in reading["readings"]:
                print(f"  {x['factor']} {x['value']}: selisih {x['diff']}, rasio sd {x['ratio_to_sd']}, "
                      f"bermakna {x['bermakna']}")
        print(f"tabel ditulis ke {a.out_csv}")
    write_json(a.out, report)
    print(f"laporan ditulis ke {a.out}")
    if not ok_checks:
        return 1
    return 0 if complete else 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ringkasan hasil")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--lr-selection", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ablation", action="store_true", help="Tahap 7: ablation.csv dan ablation.json")
    p.add_argument("--final-metrics")
    p.add_argument("--val-access-log")
    p.add_argument("--out-csv")
    p.add_argument("--k-sd", type=float, default=K_SD)
    p.add_argument("--no-check-weights", action="store_true",
                   help="untuk salinan di laptop tanpa weights_final.pt, bukan untuk Colab")
    a = p.parse_args(argv)
    if a.ablation:
        need = [n for n in ("final_metrics", "val_access_log", "out_csv") if getattr(a, n) is None]
        if need:
            p.error(f"--ablation butuh {', '.join('--' + n.replace('_', '-') for n in need)}")
        return main_ablation(a)
    return main_final(a)


if __name__ == "__main__":
    sys.exit(main())
