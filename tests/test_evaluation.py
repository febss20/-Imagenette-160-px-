"""Tes pengukuran komputasi dan keputusan kontingensi (RENCANA_IMPLEMENTASI Tahap 4)."""

import math

import pytest
import torch
from conftest import build_fake_imagenette, load_script
from torchvision.datasets import ImageFolder

from rxnet.ablation import (
    PLAN_OPTIONS,
    REPORT_EPOCH_MINUTES,
    RUN_PLAN,
    decide_plan,
    project,
    steps_per_epoch,
)
from rxnet.common.io import read_json, write_json
from rxnet.data import make_stratified_split, save_split
from rxnet.evaluation import measure_inference, measure_train_step
from rxnet.model import resnext26_32x4d
from rxnet.train import set_seed


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    sizes = {f"n{i:03d}": 6 for i in range(10)}
    root = build_fake_imagenette(tmp_path_factory.mktemp("fake_eval"), sizes, {k: 1 for k in sizes})
    ds = ImageFolder(root / "train")
    tr, va = make_stratified_split(ds.targets, 0.2, 0)
    split = root / "split.json"
    save_split(split, ds, root, tr, va, seed=0, val_frac=0.2)
    return root, split


def test_measure_inference_cpu():
    set_seed(0)
    r = measure_inference(resnext26_32x4d(10), "cpu", n_warmup=1, n_iter=3, input_shape=(1, 3, 64, 64))
    assert r["n_iter"] == 3 and r["batch_size"] == 1
    assert 0 < r["ms_per_image_min"] <= r["ms_per_image_median"] <= r["ms_per_image_max"]
    assert math.isfinite(r["ms_per_image_mean"])


def test_measure_train_step_cpu_updates_weights():
    set_seed(0)
    model = resnext26_32x4d(10)
    w0 = model.fc.weight.detach().clone()
    r = measure_train_step(model, 2, "cpu", n_warmup=2, n_iter=2, img_size=64)
    assert r["s_per_batch"] > 0 and r["nonfinite_steps"] == 0
    assert r["peak_mem_gb"] is None and r["activation_gb"] is None
    assert model.training and not torch.equal(model.fc.weight, w0)
    with pytest.raises(ValueError):
        measure_train_step(model, 2, "cpu", n_warmup=1, n_iter=1, img_size=64)


def test_report_estimate_matches_appendix():
    mod = load_script("bench_complexity")
    r50 = mod.report_estimate("resnext50_32x4d", 64, 1_380_732_928, 23_000_394)
    assert round(r50["s_per_batch_formula"], 3) == 0.327
    assert round(r50["mem_gb_rule"], 2) == 3.78 and r50["mem_gb_stated"] == 3.8
    assert round(mod.report_estimate("resnext50_32x4d", 128, 1_380_732_928, 23_000_394)["mem_gb_rule"], 2) == 7.28
    r26 = mod.report_estimate("resnext26_32x4d", 64, 806_113_280, 13_360_970)
    assert round(r26["s_per_batch_formula"], 3) == 0.191 and round(r26["mem_gb_rule"], 2) == 2.40


def test_bench_complexity_cpu(tmp_path):
    mod = load_script("bench_complexity")
    out = tmp_path / "complexity.json"
    rc = mod.main(["--device", "cpu", "--inference-archs", "resnext26_32x4d", "--train-configs",
                   "resnext26_32x4d:2", "--n-warmup", "2", "--n-iter", "1", "--inf-warmup", "1", "--inf-iter", "2",
                   "--img-size", "64", "--out", str(out)])
    rep = read_json(out)
    assert rc == 0 and rep["ok"]
    assert rep["params_total"] == 23_000_394 and rep["macs_total"] == 1_380_732_928
    assert rep["final_feature_map"] == [2048, 4, 4] and rep["receptive_field"] == 427
    assert rep["models"]["resnext26_32x4d"]["params_total"] == 13_360_970
    (step,) = rep["train_step"]
    assert step["arch"] == "resnext26_32x4d" and step["batch_size"] == 2 and not step["oom"]
    assert step["report"]["s_per_batch_formula"] == pytest.approx(6 * 806_113_280 * 2 / 1.62e12)
    assert "resnext26_32x4d" in rep["inference"]


def test_run_plan_matches_table_6_6():
    assert [r["run_id"] for r in RUN_PLAN] == [f"r0{i}" for i in range(1, 10)]
    assert sum(r["epochs"] for r in RUN_PLAN) == 275
    # Bagian 6 versi awal menulis 37.555 (salah jumlah di dokumen rencana, bukan angka Laporan).
    assert sum(steps_per_epoch(r["batch_size"]) * r["epochs"] for r in RUN_PLAN) == 38_555
    assert [steps_per_epoch(b) for b in (32, 64, 128)] == [266, 133, 66]
    assert [r["lr"] for r in RUN_PLAN[:3]] == [0.01, 0.05, 0.1]
    assert [r["seed"] for r in RUN_PLAN[3:5]] == [1, 2]


def test_projection_with_report_minutes_reproduces_report():
    full, no_batch, r26 = (project(o, REPORT_EPOCH_MINUTES) for o in PLAN_OPTIONS)
    assert full["minutes"] == pytest.approx(206.25)
    assert full["sessions"] == pytest.approx({"A": 67.5, "B": 93.75, "C": 45.0})
    assert full["rows"][6]["cumulative_minutes"] == pytest.approx(161.25)
    assert no_batch["minutes"] == pytest.approx(161.25) and round(no_batch["hours"], 2) == 2.69
    assert r26["epochs"] == 215 and r26["minutes"] == pytest.approx(94.6)
    assert round(r26["hours"], 2) == 1.58


@pytest.mark.parametrize("budget,status,decision", [
    (None, "menunggu_anggaran", None),
    (210.0, "diputuskan", "penuh"),
    (170.0, "diputuskan", "tanpa_ablasi_batch"),
    (100.0, "diputuskan", "resnext26"),
    (50.0, "tidak_muat", None),
])
def test_decide_plan_order(budget, status, decision):
    d = decide_plan(REPORT_EPOCH_MINUTES, budget)
    assert d["status"] == status and d["decision"] == decision


def test_projection_with_missing_config():
    minutes = {k: v for k, v in REPORT_EPOCH_MINUTES.items() if not k.endswith(":128")}
    d = decide_plan(minutes, 1000.0)
    full = d["options"][0]
    assert full["minutes"] is None and full["fits"] is None and full["missing"] == ["resnext50_32x4d:128"]
    assert d["decision"] == "tanpa_ablasi_batch"


def test_full_epoch_cpu(fake, tmp_path):
    root, split = fake
    mod = load_script("sanity_50batch")
    e = mod.full_epoch(root, split, "resnext26_32x4d", 8, torch.device("cpu"), 0, tmp_path, lr=0.01,
                       loader_kwargs={"img_size": 64, "resize_eval": 73})
    assert e["n_train"] == 48 and e["expected_steps"] == 6 and e["train_steps"] == 6 and not e["diverged"]
    assert e["t_epoch_s"] == pytest.approx(e["t_train_s"] + e["t_val_s"])
    assert e["minutes_per_epoch_with_ckpt"] == pytest.approx((e["t_epoch_s"] + e["t_ckpt_save_s"]) / 60)
    assert e["report_t_epoch_s"] == 26.4 and e["ckpt_size_bytes"] > 0
    assert list(tmp_path.iterdir()) == []


def test_full_epoch_main_records_oom(tmp_path, monkeypatch):
    mod = load_script("sanity_50batch")

    def fake_epoch(data_root, split_file, arch, b, *args, **kwargs):
        if b == 128:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. uji")
        return {"arch": arch, "batch_size": b, "oom": False, "expected_steps": 8522 // b,
                "train_steps": 8522 // b, "diverged": False, "report_t_epoch_s": 45.0, "t_epoch_s": 40.0,
                "t_train_s": 38.0, "t_val_s": 2.0, "s_per_step": 0.28, "t_ckpt_save_s": 0.7}

    monkeypatch.setattr(mod, "full_epoch", fake_epoch)
    out = tmp_path / "fe.json"
    rc = mod.main(["--full-epoch", "--data-root", "x", "--device", "cpu", "--num-workers", "0",
                   "--ckpt-dir", str(tmp_path), "--out", str(out)])
    rep = read_json(out)
    assert rc == 0 and rep["ok"] and rep["mode"] == "full_epoch"
    assert [e["batch_size"] for e in rep["epochs"]] == [64, 32, 64, 128] and rep["epochs"][3]["oom"]
    oom_check = [c for c in rep["checks"] if "OOM" in c["name"]]
    assert len(oom_check) == 1 and not oom_check[0]["ok"] and not oom_check[0]["blocking"]


def test_plan_decision_script(tmp_path):
    mod = load_script("plan_decision")
    src = {"commit": "abc", "gpu": "Tesla T4", "epochs": [
        {"arch": "resnext50_32x4d", "batch_size": 64, "oom": False, "minutes_per_epoch_with_ckpt": 0.7},
        {"arch": "resnext50_32x4d", "batch_size": 32, "oom": False, "minutes_per_epoch_with_ckpt": 0.8},
        {"arch": "resnext26_32x4d", "batch_size": 64, "oom": False, "minutes_per_epoch_with_ckpt": 0.4},
        {"arch": "resnext50_32x4d", "batch_size": 128, "oom": False, "minutes_per_epoch_with_ckpt": 0.65},
    ]}
    write_json(tmp_path / "fe.json", src)
    out = tmp_path / "plan_decision.json"
    assert mod.main(["--epoch-times", str(tmp_path / "fe.json"), "--budget-min", "300", "--budget-note", "uji",
                     "--out", str(out)]) == 0
    d = read_json(out)
    expected = 30 * 0.7 * 5 + 15 * 0.7 + 50 * 0.7 + 30 * 0.8 + 30 * 0.65
    assert d["budget_note"] == "uji"
    assert d["decision"] == "penuh" and d["measured"]["options"][0]["minutes"] == pytest.approx(expected)
    assert d["report_based"]["options"][0]["minutes"] == pytest.approx(206.25)
    src["epochs"][3] = {"arch": "resnext50_32x4d", "batch_size": 128, "oom": True}
    write_json(tmp_path / "fe.json", src)
    mod.main(["--epoch-times", str(tmp_path / "fe.json"), "--out", str(out)])
    d = read_json(out)
    assert d["status"] == "menunggu_anggaran" and d["oom"] == ["resnext50_32x4d:128"] and d["notes"]
