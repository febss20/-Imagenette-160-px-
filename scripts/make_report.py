"""Bahan Laporan dari berkas di results/ saja (RENCANA_IMPLEMENTASI Tahap 8).

Keluaran di --out (bawaan results/report):
- tabel_hasil.md: hasil val/, metrik per kelas, Tabel 6.6, 6.7, 6.8 versi terukur, dan tabel ablasi. Setiap tabel
  diberi daftar sumber.
- gambar/: kurva latih (run akhir, ablasi lr, epoch, batch), grafik garis ablasi, confusion matrix jumlah 3 seed
  dan per seed (N-09).
- lampiran_6A_kode_model.md dan lampiran_6B_ringkasan_model.md.
- report_manifest.json: sha256 setiap berkas masukan dan keluaran, serta daftar cek.

Sebelum menulis, skrip mengecek bahwa berkas hasil saling cocok: seleksi lr*, evaluasi akhir, dan ringkasan ablasi
lulus, kesembilan run selesai, log akses val/ 3 baris, ablation.csv sama dengan ablation.json, total ringkasan
model sama dengan complexity.json. Bila satu cek gagal, tidak ada berkas yang ditulis (kode keluar 1).
Tidak ada GPU dan val/ yang dipakai.

Pemakaian (laptop):
    python scripts/make_report.py --results results --out results/report
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import matplotlib

from rxnet.ablation import CSV_COLUMNS, RUN_PLAN
from rxnet.common.io import read_csv_rows, read_json, sha256_file, write_json
from rxnet.evaluation import read_access_log
from rxnet.model import build_model
from rxnet.report import (fmt, fmt_lr, model_code_markdown, model_summary, summary_markdown, table_6_7, table_6_8,
                          table_ablation, table_main_results, table_per_class, table_runs)

REPO = Path(__file__).resolve().parents[1]
MODEL_FILES = ["src/rxnet/model/blocks.py", "src/rxnet/model/resnext.py", "src/rxnet/model/init.py"]
INPUTS = ["lr_selection.json", "eval_final.json", "final_metrics.json", "ablation.json", "ablation.csv",
          "complexity.json", "sanity_full_epoch_colab.json", "val_access_log.jsonl"]


def _csv_equal(csv_rows: list[dict], json_rows: list[dict]) -> bool:
    if len(csv_rows) != len(json_rows):
        return False
    for c, j in zip(csv_rows, json_rows):
        for k in CSV_COLUMNS:
            v = j[k]
            want = "true" if v is True else "false" if v is False else "" if v is None else repr(v) \
                if isinstance(v, float) else str(v)
            if c[k] != want:
                return False
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tabel, gambar, dan lampiran untuk Laporan")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/report")
    a = p.parse_args(argv)
    res, out = Path(a.results), Path(a.out)

    checks: list[dict] = []

    def add(name, expected, actual, ok):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": bool(ok)})

    missing = [n for n in INPUTS if not (res / n).exists()]
    add("berkas masukan ada", [], missing, not missing)
    if missing:
        return _report_fail(checks)
    sel, ev, fm = (read_json(res / n) for n in ("lr_selection.json", "eval_final.json", "final_metrics.json"))
    abl, cx, fe = (read_json(res / n) for n in ("ablation.json", "complexity.json", "sanity_full_epoch_colab.json"))
    add("lr_selection.json lulus", True, sel.get("ok"), sel.get("ok") is True)
    add("eval_final.json lulus", True, ev.get("ok"), ev.get("ok") is True)
    add("ablation.json lulus dan lengkap", True, abl.get("ok"), abl.get("ok") is True)
    add("complexity.json dan sanity_full_epoch_colab.json lulus di T4", [True, True, "Tesla T4"],
        [cx.get("ok"), fe.get("ok"), cx.get("gpu")], cx.get("ok") is True and fe.get("ok") is True
        and "T4" in str(cx.get("gpu")))
    final_ids = [sel.get("seed0_run_id")] + [r["run_id"] for r in RUN_PLAN if r["stage"] == "final"]
    add("run akhir sama di lr_selection, eval_final, final_metrics", final_ids,
        {"eval_final": ev.get("run_ids"), "final_metrics": fm.get("run_ids")},
        ev.get("run_ids") == fm.get("run_ids") == final_ids)
    log_ids = sorted(e.get("run_id") for e in read_access_log(res / "val_access_log.jsonl"))
    add("log akses val/ 3 baris untuk run akhir (R10)", sorted(final_ids), log_ids, log_ids == sorted(final_ids))
    add("ablation.csv sama dengan baris ablation.json", True, None,
        _csv_equal(read_csv_rows(res / "ablation.csv"), abl.get("rows", [])))

    summaries, logs = {}, {}
    for plan in RUN_PLAN:
        d = res / "runs" / plan["run_id"]
        ok = (d / "run_summary.json").exists() and (d / "epoch_log.csv").exists()
        s = read_json(d / "run_summary.json") if ok else {}
        rows = read_csv_rows(d / "epoch_log.csv") if ok else []
        add(f"{plan['run_id']}: selesai {plan['epochs']} epoch dengan log lengkap", plan["epochs"],
            {"status": s.get("status"), "epochs_done": s.get("epochs_done"), "log": len(rows)},
            s.get("status") == "selesai" and s.get("epochs_done") == plan["epochs"] == len(rows))
        summaries[plan["run_id"]], logs[plan["run_id"]] = s, rows

    arch = summaries[final_ids[0]].get("arch", "resnext50_32x4d")
    try:
        ms = model_summary(build_model(arch, 10))
        add("total ringkasan model sama dengan complexity.json", [cx.get("params_total"), cx.get("macs_total")],
            [ms["params_total"], ms["macs_total"]],
            [ms["params_total"], ms["macs_total"]] == [cx.get("params_total"), cx.get("macs_total")])
    except ValueError as e:
        ms = None
        add("total ringkasan model sama dengan count_params dan count_macs", True, str(e), False)

    if not all(c["ok"] for c in checks):
        return _report_fail(checks)

    from rxnet.report import figures as F  # matplotlib baru dimuat bila semua cek lulus

    tables = [table_main_results(fm), table_per_class(fm), table_runs(RUN_PLAN, summaries, sel["lr_star"]),
              table_6_7(cx, fm, summaries), table_6_8(cx, fe), table_ablation(abl)]
    md = ["# Tabel hasil implementasi acuan ResNeXt-50 (32×4d) pada Imagenette 160 px", "",
          "Dibuat oleh `scripts/make_report.py` dari berkas di `results/`. Angka Laporan hanya muncul di kolom "
          "berlabel Laporan.", ""]
    for i, t in enumerate(tables, 1):
        md += [f"## Tabel {i}. {t['title']}", "", t["markdown"], ""]
    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def write_text(name, text):
        path = out / name
        path.write_text(text.rstrip("\n") + "\n", encoding="utf-8", newline="\n")
        written[name] = path

    write_text("tabel_hasil.md", "\n".join(md))
    write_text("lampiran_6B_ringkasan_model.md", "\n".join([
        "# Lampiran 6.B Ringkasan Model", "", summary_markdown(ms, arch, fmt), "",
        "Sumber: `rxnet.report.model_summary` atas `rxnet.model.build_model`. Total parameter dan MACs sama dengan "
        "`results/complexity.json` (params_total, macs_total)."]))
    write_text("lampiran_6A_kode_model.md", "\n".join([
        "# Lampiran 6.A Kode Definisi Model", "",
        "Kode di bawah disalin apa adanya dari repo implementasi acuan.", "",
        model_code_markdown([REPO / f for f in MODEL_FILES], REPO)]))

    fig_dir = out / "gambar"
    seeds = dict(zip(fm["run_ids"], fm["seeds"]))
    curve_sets = {
        "kurva_latih_akhir.png": (fm["run_ids"], f"Kurva latih run akhir (lr* = {fmt_lr(sel['lr_star'])}, B = 64, 30 epoch)",
                                  {r: f"{r} seed {seeds[r]}" for r in fm["run_ids"]}),
        "kurva_latih_ablasi_lr.png": (["r01", "r02", "r03"], "Kurva latih ablasi learning rate",
                                      {r: f"{r} lr {fmt_lr(summaries[r]['lr'])}" for r in ("r01", "r02", "r03")}),
        "kurva_latih_ablasi_epoch.png": (["r06", "r01", "r07"], "Kurva latih ablasi epoch",
                                         {r: f"{r} {summaries[r]['epochs']} epoch" for r in ("r06", "r01", "r07")}),
        "kurva_latih_ablasi_batch.png": (["r08", "r01", "r09"], "Kurva latih ablasi batch size",
                                         {r: f"{r} B {summaries[r]['batch_size']}" for r in ("r08", "r01", "r09")}),
    }
    for name, (ids, title, labels) in curve_sets.items():
        written[f"gambar/{name}"] = Path(F.plot_training_curves({r: logs[r] for r in ids}, title,
                                                                fig_dir / name, labels))
    written["gambar/ablasi.png"] = Path(F.plot_ablation(abl["rows"], abl["reading"], fig_dir / "ablasi.png"))
    written["gambar/confusion_matrix_3seed.png"] = Path(F.plot_confusion(
        fm["confusion_matrix_sum"], fm["class_names"],
        f"Confusion matrix val/, jumlah 3 seed ({fmt(3 * fm['n_images'], 0)} prediksi)",
        fig_dir / "confusion_matrix_3seed.png"))
    for rid, seed in seeds.items():
        name = f"gambar/confusion_matrix_{rid}.png"
        written[name] = Path(F.plot_confusion(fm["confusion_matrix_per_seed"][str(seed)], fm["class_names"],
                                              f"Confusion matrix val/, {rid} seed {seed}", out / name))

    inputs = {n: sha256_file(res / n) for n in INPUTS}
    for rid in summaries:
        for n in ("run_summary.json", "epoch_log.csv"):
            inputs[f"runs/{rid}/{n}"] = sha256_file(res / "runs" / rid / n)
    for f in MODEL_FILES:  # akhir baris LF supaya sama di semua mesin
        inputs[f] = hashlib.sha256((REPO / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    manifest = {"ok": True, "inputs_sha256": inputs,
                "outputs_sha256": {n: sha256_file(pth) for n, pth in sorted(written.items())},
                "tables": [{"no": i, "title": t["title"], "sources": t["sources"]} for i, t in enumerate(tables, 1)],
                "matplotlib": matplotlib.__version__, "checks": checks,
                "keterangan": "sha256 gambar PNG bisa berbeda antarversi matplotlib. Isi tabel Markdown tidak "
                              "bergantung pada versi pustaka. sha256 berkas Markdown dihitung dengan akhir baris "
                              "LF, sama dengan isi berkas di git. Checkout di Windows dengan core.autocrlf bisa "
                              "mengubahnya menjadi CRLF."}
    write_json(out / "report_manifest.json", manifest)
    for c in checks:
        print(f"[LULUS] {c['name']}")
    print(f"{len(written)} berkas ditulis ke {out}")
    return 0


def _report_fail(checks) -> int:
    for c in checks:
        print(f"[{'LULUS' if c['ok'] else 'GAGAL'}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    print("cek gagal, tidak ada berkas yang ditulis")
    return 1


if __name__ == "__main__":
    sys.exit(main())
