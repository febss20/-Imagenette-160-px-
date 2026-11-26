"""Tes tabel, gambar, dan ringkasan model (RENCANA_IMPLEMENTASI Tahap 8)."""

import json
import shutil

import pytest
from conftest import REPO_ROOT, load_script

from rxnet.ablation import RUN_PLAN
from rxnet.common.io import read_json
from rxnet.evaluation import count_macs, count_params
from rxnet.model import resnext26_32x4d, resnext50_32x4d
from rxnet.report import (fmt, fmt_lr, model_summary, summary_markdown, table_6_7, table_6_8, table_ablation,
                          table_main_results, table_per_class, table_runs)

RESULTS = REPO_ROOT / "results"
HAVE_RESULTS = all((RESULTS / n).exists() for n in ("final_metrics.json", "ablation.json", "complexity.json"))


def test_fmt_follows_report_style():
    assert fmt(0.794394) == "0,7944" and fmt(23_000_394) == "23.000.394" and fmt(1_380_732_928) == "1.380.732.928"
    assert fmt(-0.5, 2) == "−0,50" and fmt(38, 0, sign=True) == "+38" and fmt(1234.5, 1) == "1.234,5"
    assert fmt(None) == "-" and fmt(float("nan")) == "-"
    assert [fmt_lr(x) for x in (0.01, 0.05, 0.1)] == ["0,01", "0,05", "0,1"]


@pytest.mark.parametrize("build,blocks", [(resnext50_32x4d, 16), (resnext26_32x4d, 8)])
def test_model_summary_totals_match_complexity(build, blocks):
    m = build(10)
    s = model_summary(m)
    assert s["params_total"] == count_params(m) and s["macs_total"] == count_macs(m)["total"]
    assert s["n_blocks"] == blocks and len(s["rows"]) == blocks + 3
    rows = {r["name"]: r for r in s["rows"]}
    assert rows["stem"]["output_shape"] == [64, 32, 32] and rows["fc"]["output_shape"] == [10]
    assert rows["stages.3.0"]["output_shape"] == [2048, 4, 4]
    md = summary_markdown(s, "x", fmt)
    assert md.count("\n| ") == blocks + 5  # kepala tabel, blocks + 3 baris, baris total


def test_model_summary_matches_appendix_a():
    rows = model_summary(resnext50_32x4d(10))["rows"]
    by_part = {}
    for r in rows:
        by_part[r["part"]] = by_part.get(r["part"], 0) + r["params"]
    assert by_part == {"stem": 9536, "tahap1": 205824, "tahap2": 1197056, "tahap3": 7022592, "tahap4": 14544896,
                       "avgpool": 0, "fc": 20490}


@pytest.mark.skipif(not HAVE_RESULTS, reason="results/ belum lengkap")
def test_tables_from_committed_results():
    fm = read_json(RESULTS / "final_metrics.json")
    cx = read_json(RESULTS / "complexity.json")
    fe = read_json(RESULTS / "sanity_full_epoch_colab.json")
    abl = read_json(RESULTS / "ablation.json")
    summaries = {p["run_id"]: read_json(RESULTS / "runs" / p["run_id"] / "run_summary.json") for p in RUN_PLAN}
    main = table_main_results(fm)["markdown"]
    assert "0,7944 ± 0,0062" in main and "0,7947 ± 0,0066" in main and "3.140/3.925" in main
    per_class = table_per_class(fm)["markdown"]
    assert per_class.count("\n| n0") == 10
    runs = table_runs(RUN_PLAN, summaries, fm["lr_star"])["markdown"]
    assert "**275**" in runs and "**206,3**" in runs
    t67 = table_6_7(cx, fm, summaries)["markdown"]
    assert "23.000.394" in t67 and "1.380.732.928" in t67 and "6,99 ms" in t67
    t68 = table_6_8(cx, fe)["markdown"]
    assert "| Dasar 32×4d, Laporan | 23,00 | 1,39 | 0,33 | 1,6 | 0,75 | 3,8 |" in t68
    abl_md = table_ablation(abl)["markdown"]
    assert "−51 gambar | −2,26 | ya" in abl_md and "+38 gambar | +1,69 | tidak" in abl_md
    for t in (main, per_class, runs, t67, t68, abl_md):
        assert "Sumber: `results/" in t


def test_figures_write_png(tmp_path):
    from rxnet.report import figures as F
    rows = [{"epoch": e, "train_loss": 2 / e, "val_loss": 2.2 / e, "train_acc": 1 - 1 / (e + 1),
             "val_acc": 1 - 1.1 / (e + 1)} for e in range(1, 6)]
    p = F.plot_training_curves({"a": rows, "b": rows}, "uji", tmp_path / "k.png")
    with pytest.raises(ValueError):
        F.plot_training_curves({str(i): rows for i in range(4)}, "uji", tmp_path / "x.png")
    cm = [[5, 1], [2, 4]]
    q = F.plot_confusion(cm, ["a", "b"], "uji", tmp_path / "cm.png")
    with pytest.raises(ValueError):
        F.plot_confusion(cm, ["a", "b", "c"], "uji", tmp_path / "x.png")
    base = {"is_base": True, "val_acc_last": 0.8, "val_correct_last": 758, "t_epoch_mean_s": 43.0}
    abl_rows = [{**base, "factor": "epochs", "value": 30},
                {**base, "factor": "epochs", "value": 15, "is_base": False, "val_acc_last": 0.7, "val_correct_last": 663}]
    r = F.plot_ablation(abl_rows, {"threshold": 0.0476}, tmp_path / "ab.png")
    for path in (p, q, r):
        assert open(path, "rb").read(8) == b"\x89PNG\r\n\x1a\n"


@pytest.mark.skipif(not HAVE_RESULTS, reason="results/ belum lengkap")
def test_make_report_script(tmp_path):
    mod = load_script("make_report")
    out = tmp_path / "report"
    assert mod.main(["--results", str(RESULTS), "--out", str(out)]) == 0
    man = read_json(out / "report_manifest.json")
    assert man["ok"] and all(c["ok"] for c in man["checks"])
    assert len(man["outputs_sha256"]) == 12 and "gambar/ablasi.png" in man["outputs_sha256"]
    assert (out / "lampiran_6B_ringkasan_model.md").read_text(encoding="utf-8").count("23.000.394") == 1
    assert "def resnext50_32x4d" in (out / "lampiran_6A_kode_model.md").read_text(encoding="utf-8")

    # Hasil yang tidak saling cocok ditolak tanpa menulis berkas.
    bad = tmp_path / "bad"
    shutil.copytree(RESULTS, bad, ignore=shutil.ignore_patterns("report"))
    log = bad / "val_access_log.jsonl"
    log.write_text(log.read_text(encoding="utf-8") + json.dumps({"run_id": "r06"}) + "\n", encoding="utf-8")
    assert mod.main(["--results", str(bad), "--out", str(tmp_path / "bad_out")]) == 1
    assert not (tmp_path / "bad_out").exists()


@pytest.mark.skipif(not (RESULTS / "report" / "report_manifest.json").exists(), reason="laporan belum dibuat")
def test_committed_report_tables_are_current(tmp_path):
    """tabel_hasil.md dan lampiran yang di-commit sama dengan hasil buat ulang dari results/ sekarang."""
    mod = load_script("make_report")
    out = tmp_path / "report"
    assert mod.main(["--results", str(RESULTS), "--out", str(out)]) == 0
    for name in ("tabel_hasil.md", "lampiran_6A_kode_model.md", "lampiran_6B_ringkasan_model.md"):
        committed = (RESULTS / "report" / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert committed == (out / name).read_text(encoding="utf-8"), name
