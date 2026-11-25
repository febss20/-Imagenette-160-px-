"""Tes ringkasan ablasi (RENCANA_IMPLEMENTASI Tahap 7, ABL-01 sampai ABL-10, TEMUAN-07, R10)."""

import json
import shutil

import pytest
from conftest import REPO_ROOT, load_script

from rxnet.ablation import (CSV_COLUMNS, LR_STAR, RUN_PLAN, read_ablation, run_config, run_record,
                            summarize_ablation)
from rxnet.common.io import read_csv_rows, read_json, sha256_file, write_csv_rows, write_json
from rxnet.train import LOG_FIELDS, config_sha256, lr_at_epoch

BASE = read_json(REPO_ROOT / "configs" / "base.json")
LR0 = 0.01
CORRECT = {"r01": 763, "r02": 755, "r03": 697, "r06": 740, "r07": 790, "r08": 770, "r09": 700}


def fabricate(runs, plan, correct, t_epoch=43.0, t_max=None, lr_shift=0.0):
    lr = LR0 if plan["lr"] == LR_STAR else plan["lr"]
    d = runs / plan["run_id"]
    d.mkdir(parents=True)
    cfg = run_config(plan, BASE, lr, runs_root=str(runs))
    if t_max is not None:
        cfg["scheduler"]["t_max"] = t_max
    sha = config_sha256(cfg)
    write_json(d / "config.json", {**cfg, "config_sha256": sha})
    n, acc = plan["epochs"], correct / 947
    rows = [{"run_id": plan["run_id"], "epoch": e, "lr": repr(lr_at_epoch(lr, e, n) + lr_shift),
             "train_loss": "1.0", "train_acc": "0.5", "val_loss": "0.6" if e == n else "1.0",
             "val_acc": repr(acc) if e == n else "0.5", "train_steps": 8522 // plan["batch_size"],
             "t_train_s": "40.0", "t_val_s": "2.0", "t_epoch_s": repr(t_epoch),
             "gpu_mem_peak_mb": "7601.0" if e == 1 else repr(2000.0 + e),
             "timestamp_utc": "2026-11-25T00:00:00+00:00"} for e in range(1, n + 1)]
    write_csv_rows(d / "epoch_log.csv", LOG_FIELDS, rows)
    (d / "weights_final.pt").write_bytes(plan["run_id"].encode())
    write_json(d / "run_summary.json", {
        "run_id": plan["run_id"], "status": "selesai", "epochs_done": n, "epochs": n, "lr": lr,
        "seed": plan["seed"], "batch_size": plan["batch_size"], "arch": "resnext50_32x4d",
        "final": {"val_acc": acc, "val_loss": 0.6, "train_acc": 0.5, "train_loss": 1.0},
        "time": {"mean_t_epoch_s": t_epoch, "n_resume": 0}, "config_sha256": sha,
        "sessions": [{"start_epoch": 1, "commit": "abc", "clean": True}], "lr_max_abs_diff": 0.0,
        "weights_sha256": sha256_file(d / "weights_final.pt")})


@pytest.fixture()
def env(tmp_path):
    runs = tmp_path / "runs"
    for plan in RUN_PLAN:
        if plan["stage"] != "final":
            fabricate(runs, plan, CORRECT[plan["run_id"]], t_epoch=40.0 + plan["batch_size"] / 64)
    res = tmp_path / "results"
    res.mkdir()
    write_json(res / "lr_selection.json", {"ok": True, "lr_star": LR0, "run_id": "r01", "seed0_run_id": "r01"})
    sha = {"r01": "a" * 64, "r04": "b" * 64, "r05": "c" * 64}
    write_json(res / "final_metrics.json", {
        "lr_star": LR0, "run_ids": ["r01", "r04", "r05"], "weights_sha256": sha,
        "val_internal_acc_last": {"values": [763 / 947, 724 / 947, 763 / 947], "mean": 0.79,
                                  "sd": 0.023776832627661414, "ddof": 1, "n": 3}})
    log = res / "val_access_log.jsonl"
    log.write_text("".join(json.dumps({"run_id": k, "weights_sha256": v}) + "\n" for k, v in sha.items()),
                   encoding="utf-8")
    args = ["--ablation", "--runs-dir", str(runs), "--lr-selection", str(res / "lr_selection.json"),
            "--final-metrics", str(res / "final_metrics.json"), "--val-access-log", str(log),
            "--out-csv", str(res / "ablation.csv"), "--out", str(res / "ablation.json")]
    return runs, res, args


def failed_checks(res):
    return [c["name"] for c in read_json(res / "ablation.json")["checks"] if not c["ok"]]


def test_summarize_ablation_rows_share_base_point(env):
    runs, _, _ = env
    rows = summarize_ablation(sorted(runs.iterdir()), LR0)
    assert [(r["factor"], r["value"], r["run_id"], r["is_base"]) for r in rows] == [
        ("lr", 0.01, "r01", True), ("lr", 0.05, "r02", False), ("lr", 0.1, "r03", False),
        ("epochs", 15, "r06", False), ("epochs", 30, "r01", True), ("epochs", 50, "r07", False),
        ("batch_size", 32, "r08", False), ("batch_size", 64, "r01", True), ("batch_size", 128, "r09", False)]
    rec = run_record(runs / "r07")
    assert rec["gpu_mem_peak_mb"] == 2050.0 and rec["gpu_mem_peak_epoch1_mb"] == 7601.0
    assert rec["val_correct_last"] == 790 and rec["train_steps_per_epoch"] == 133
    assert run_record(runs / "r08")["train_steps_per_epoch"] == 266
    assert run_record(runs / "r09")["train_steps_per_epoch"] == 66


def test_summarize_ablation_rejects_non_ablation_runs(env, tmp_path):
    runs, _, _ = env
    fabricate(tmp_path / "x", RUN_PLAN[3], 724)  # r04, seed 1
    with pytest.raises(ValueError, match="seed"):
        summarize_ablation([runs / "r01", tmp_path / "x" / "r04"], LR0)
    with pytest.raises(ValueError, match="titik dasar"):
        summarize_ablation([runs / "r02", runs / "r03"], LR0)
    two = dict(RUN_PLAN[7], run_id="r10", epochs=15)  # B = 32 dan 15 epoch sekaligus
    fabricate(tmp_path / "y", two, 700)
    with pytest.raises(ValueError, match="satu faktor"):
        summarize_ablation([runs / "r01", tmp_path / "y" / "r10"], LR0)


def test_read_ablation_rule():
    base = {"factor": "epochs", "value": 30, "run_id": "r01", "is_base": True, "status": "selesai",
            "val_acc_last": 763 / 947, "val_correct_last": 763, "t_epoch_mean_s": 43.0}
    rows = [base,
            {**base, "value": 15, "run_id": "r06", "is_base": False, "val_acc_last": 740 / 947,
             "val_correct_last": 740},
            {**base, "value": 50, "run_id": "r07", "is_base": False, "val_acc_last": 810 / 947,
             "val_correct_last": 810, "t_epoch_mean_s": 44.0}]
    r = read_ablation(rows, sd=0.0238)
    assert r["threshold"] == 2 * 0.0238
    a, b = r["readings"]
    assert a["diff_correct"] == -23 and a["bermakna"] is False
    assert abs(a["ratio_to_sd"] - (740 - 763) / 947 / 0.0238) < 1e-12
    assert b["diff_correct"] == 47 and b["bermakna"] is True and b["t_epoch_ratio_to_base"] == 44.0 / 43.0
    assert r["order_by_val_acc"] == {"epochs": [50, 30, 15]}
    with pytest.raises(ValueError):
        read_ablation(rows, sd=0.0)


def test_summarize_ablation_script_complete(env):
    _, res, args = env
    mod = load_script("summarize")
    assert mod.main(args) == 0
    rep = read_json(res / "ablation.json")
    assert rep["ok"] and rep["base_run_id"] == "r01" and rep["missing_runs"] == []
    assert all(c["ok"] for c in rep["checks"])
    rows = read_csv_rows(res / "ablation.csv")
    assert list(rows[0]) == CSV_COLUMNS and len(rows) == 9
    assert [r["is_base"] for r in rows].count("true") == 3
    assert {x["run_id"]: x["bermakna"] for x in rep["reading"]["readings"]} == {
        "r02": False, "r03": True, "r06": False, "r07": False, "r08": False, "r09": True}


def test_summarize_ablation_script_partial_then_failures(env):
    runs, res, args = env
    mod = load_script("summarize")
    shutil.rmtree(runs / "r09")
    assert mod.main(args) == 2
    rep = read_json(res / "ablation.json")
    assert not rep["ok"] and rep["missing_runs"] == [{"run_id": "r09", "status": None}]
    assert {r["factor"] for r in read_csv_rows(res / "ablation.csv")} == {"lr", "epochs"}

    fabricate(runs, RUN_PLAN[8], 700, t_epoch=42.0)
    (res / "ablation.csv").unlink()
    log = res / "val_access_log.jsonl"
    before = log.read_text(encoding="utf-8")
    log.write_text(before + json.dumps({"run_id": "r06", "weights_sha256": "d" * 64}) + "\n", encoding="utf-8")
    assert mod.main(args) == 1 and not (res / "ablation.csv").exists()
    log.write_text(before, encoding="utf-8")
    assert mod.main(args) == 0

    shutil.rmtree(runs / "r07")
    fabricate(runs, RUN_PLAN[6], 790, lr_shift=1e-6)
    assert mod.main(args) == 1
    assert failed_checks(res) == ["r07: kolom lr di epoch_log.csv sama dengan rumus cosine T_max 50 (ABL-03)"]

    shutil.rmtree(runs / "r07")
    fabricate(runs, RUN_PLAN[6], 790, t_max=30)
    assert mod.main(args) == 1
    assert "r07: T_max sama dengan epoch run (ABL-03)" in failed_checks(res)

    shutil.rmtree(runs / "r07")
    fabricate(runs, RUN_PLAN[6], 790)
    (runs / "r08" / "weights_final.pt").write_bytes(b"lain")
    assert mod.main(args) == 1
    assert failed_checks(res) == ["r08: weights_final.pt ada dan sha256 cocok (PRT-02)"]
    assert mod.main(args + ["--no-check-weights"]) == 0
