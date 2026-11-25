"""Tes metrik, evaluasi akhir val/, dan ringkasan 3 seed (RENCANA_IMPLEMENTASI Tahap 6, PRT-04, PRT-05, R10, N-08)."""

import json
import shutil
import statistics
import sys

import pytest
import torch
from conftest import REPO_ROOT, build_fake_imagenette, load_script
from torchvision.datasets import ImageFolder

from rxnet.ablation import RUN_PLAN, run_config
from rxnet.common.io import read_json, sha256_file, write_csv_rows, write_json
from rxnet.data import make_stratified_split, save_split
from rxnet.evaluation import (
    aggregate_seeds,
    compute_metrics,
    evaluate_final,
    read_access_log,
    summarize_final,
)
from rxnet.train import LOG_FIELDS, config_sha256

BASE = read_json(REPO_ROOT / "configs" / "base.json")
TINY_MODULE = '''
import torch
from torch import nn


def resnext50_32x4d(num_classes=10):
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(4, num_classes))
'''


def test_compute_metrics_by_hand():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 0, 2]
    m = compute_metrics(y_true, y_pred, 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["top1"] == 4 / 6 and m["correct"] == 4 and m["n"] == 6
    f1 = [2 * 0.5 * 0.5 / 1.0, 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0), 2 * 1.0 * 0.5 / 1.5]
    assert abs(m["f1_macro"] - sum(f1) / 3) < 1e-15
    assert m["per_class"]["0"]["support"] == 2 and m["per_class"]["1"]["predicted"] == 3


def test_compute_metrics_matches_sklearn_with_empty_class():
    sk = pytest.importorskip("sklearn.metrics")
    g = torch.Generator().manual_seed(0)
    y_true = torch.randint(0, 10, (500,), generator=g).tolist()
    y_pred = [t if torch.rand(1, generator=g).item() < 0.6 else 9 for t in y_true]
    y_pred = [p if p != 3 else 4 for p in y_pred]  # kelas 3 tidak pernah diprediksi
    m = compute_metrics(y_true, y_pred)
    f1 = sk.f1_score(y_true, y_pred, average="macro", labels=list(range(10)), zero_division=0)
    assert abs(m["f1_macro"] - f1) < 1e-12
    assert m["confusion_matrix"] == sk.confusion_matrix(y_true, y_pred, labels=list(range(10))).tolist()
    assert m["per_class"]["3"]["precision"] == 0.0 and m["per_class"]["3"]["f1"] == 0.0
    with pytest.raises(ValueError):
        compute_metrics([0, 10], [0, 0])


def test_aggregate_seeds_uses_sample_sd():
    a = aggregate_seeds([0.80, 0.82, 0.81])
    assert a["mean"] == pytest.approx(0.81) and a["sd"] == pytest.approx(statistics.stdev([0.80, 0.82, 0.81]))
    assert a["ddof"] == 1 and a["n"] == 3
    assert aggregate_seeds([0.5])["sd"] is None


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    sizes = {f"n{i:03d}": 4 for i in range(10)}
    root = build_fake_imagenette(tmp_path / "data", sizes, {k: 2 for k in sizes})
    ds = ImageFolder(root / "train")
    tr, va = make_stratified_split(ds.targets, 0.25, 0)
    split = root / "split.json"
    save_split(split, ds, root, tr, va, seed=0, val_frac=0.25)
    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    (mod_dir / "tiny_model_t6.py").write_text(TINY_MODULE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(mod_dir))
    return root, split


def fabricate_final_run(runs, plan, lr, val_acc=0.8):
    """Folder run selesai 30 epoch dengan bobot model kecil dari tiny_model_t6 (bukan model resmi)."""
    d = runs / plan["run_id"]
    d.mkdir(parents=True)
    cfg = run_config(plan, BASE, lr, runs_root=str(runs))
    cfg["impl"] = {**cfg["impl"], "model": "tiny_model_t6"}
    sha = config_sha256(cfg)
    write_json(d / "config.json", {**cfg, "config_sha256": sha})
    rows = [{"run_id": plan["run_id"], "epoch": e, "lr": "0.0", "train_loss": "1.0", "train_acc": "0.5",
             "val_loss": "0.6", "val_acc": repr(val_acc), "train_steps": 133, "t_train_s": "40.0",
             "t_val_s": "2.0", "t_epoch_s": "42.0", "gpu_mem_peak_mb": "2800.0",
             "timestamp_utc": "2026-11-25T00:00:00+00:00"} for e in range(1, 31)]
    write_csv_rows(d / "epoch_log.csv", LOG_FIELDS, rows)
    import tiny_model_t6

    model = tiny_model_t6.resnext50_32x4d(10)
    with torch.no_grad():
        model[4].bias.add_(plan["seed"] * 0.01)
    torch.save(model.state_dict(), d / "weights_final.pt")
    write_json(d / "run_summary.json", {
        "run_id": plan["run_id"], "status": "selesai", "epochs_done": 30, "epochs": 30, "lr": lr,
        "seed": plan["seed"], "batch_size": 64, "arch": "resnext50_32x4d",
        "final": {"val_acc": val_acc, "val_loss": 0.6, "train_acc": 0.5, "train_loss": 1.0},
        "time": {"mean_t_epoch_s": 42.0, "total_s": 1260.0, "n_resume": 0},
        "config_sha256": sha, "git": {"commit": "abc", "clean": True},
        "sessions": [{"start_epoch": 1, "commit": "abc", "clean": True}], "lr_max_abs_diff": 0.0,
        "weights_final": "weights_final.pt", "weights_sha256": sha256_file(d / "weights_final.pt")})
    return d


def test_evaluate_final_logs_once_and_refuses_reaccess(fake, tmp_path):
    root, split = fake
    run = fabricate_final_run(tmp_path / "runs", RUN_PLAN[0], 0.01)
    log = tmp_path / "val_access_log.jsonl"
    kw = {"expected_n": 20, "num_workers": 0, "device": "cpu", "split_file": split, "log": lambda *_: None}

    with pytest.raises(ValueError):
        evaluate_final(run, root, log, **{**kw, "expected_n": 3925})
    assert read_access_log(log) == [], "salah jumlah gambar tidak boleh menghabiskan akses"

    ev = evaluate_final(run, root, log, **kw)
    assert ev["n_images"] == 20 and ev["weights_epoch"] == 30 and len(ev["y_pred"]) == 20
    assert ev["class_names"] == sorted(f"n{i:03d}" for i in range(10))
    assert ev["top1"] == compute_metrics(ev["y_true"], ev["y_pred"])["top1"]
    entries = read_access_log(log)
    assert len(entries) == 1 and entries[0]["run_id"] == "r01"
    assert entries[0]["weights_sha256"] == ev["weights_sha256"] == read_json(run / "run_summary.json")["weights_sha256"]

    assert evaluate_final(run, root, log, **kw) == read_json(run / "eval_val.json")
    assert len(read_access_log(log)) == 1, "panggilan ulang tidak boleh menambah akses"

    (run / "eval_val.json").unlink()
    with pytest.raises(RuntimeError):
        evaluate_final(run, root, log, **kw)
    assert len(read_access_log(log)) == 1


def test_evaluate_final_rejects_unfinished_or_tampered_run(fake, tmp_path):
    root, split = fake
    run = fabricate_final_run(tmp_path / "runs", RUN_PLAN[3], 0.01)
    log = tmp_path / "log.jsonl"
    kw = {"expected_n": 20, "num_workers": 0, "device": "cpu", "split_file": split, "log": lambda *_: None}
    s = read_json(run / "run_summary.json")
    write_json(run / "run_summary.json", {**s, "status": "terputus", "epochs_done": 12})
    with pytest.raises(ValueError):
        evaluate_final(run, root, log, **kw)
    write_json(run / "run_summary.json", {**s, "weights_sha256": "0" * 64})
    with pytest.raises(ValueError):
        evaluate_final(run, root, log, **kw)
    assert read_access_log(log) == []


def test_evaluate_final_and_summarize_scripts(fake, tmp_path):
    root, split = fake
    runs = tmp_path / "runs"
    plans = [RUN_PLAN[0], RUN_PLAN[3], RUN_PLAN[4]]
    for plan, acc in zip(plans, (0.80, 0.82, 0.81)):
        fabricate_final_run(runs, plan, 0.01, acc)
    fabricate_final_run(runs, RUN_PLAN[1], 0.05)
    sel = tmp_path / "lr_selection.json"
    write_json(sel, {"ok": True, "lr_star": 0.01, "run_id": "r01", "seed0_run_id": "r01",
                     "candidates": [{"run_id": "r01", "weights_sha256":
                                     read_json(runs / "r01" / "run_summary.json")["weights_sha256"]}]})
    log = tmp_path / "val_access_log.jsonl"
    out = tmp_path / "eval_final.json"
    not_repo = tmp_path / "bukan_repo"
    not_repo.mkdir()
    mod = load_script("evaluate_final")
    args = ["--runs-dir", str(runs), "--lr-selection", str(sel), "--data-root", str(root),
            "--val-access-log", str(log), "--repo-dir", str(not_repo), "--num-workers", "0", "--device", "cpu",
            "--expected-n", "20", "--out", str(out)]

    assert mod.main(args) == 1 and not log.exists(), "working tree tidak bersih, val/ tidak boleh dibaca"
    assert mod.main(args + ["--allow-dirty"]) == 0
    r = read_json(out)
    assert r["ok"] and r["run_ids"] == ["r01", "r04", "r05"] and r["val_access_log"]["lines"] == 3
    assert [e["run_id"] for e in read_access_log(log)] == ["r01", "r04", "r05"]
    assert mod.main(args + ["--allow-dirty"]) == 0 and len(read_access_log(log)) == 3

    summ = load_script("summarize")
    fm_path = tmp_path / "final_metrics.json"
    assert summ.main(["--runs-dir", str(runs), "--lr-selection", str(sel), "--out", str(fm_path)]) == 0
    fm = read_json(fm_path)
    assert fm["seeds"] == [0, 1, 2] and fm["lr_star"] == 0.01 and fm["top1"]["n"] == 3
    assert fm["val_internal_acc_last"]["sd"] == pytest.approx(statistics.stdev([0.80, 0.82, 0.81]))
    assert sum(map(sum, fm["confusion_matrix_sum"])) == 60
    assert set(fm["confusion_matrix_per_seed"]) == {"0", "1", "2"}

    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"run_id": "r02"}) + "\n")
    assert mod.main(args + ["--allow-dirty"]) == 1 and len(read_access_log(log)) == 4
    failed = [c["name"] for c in read_json(out)["checks"] if not c["ok"]]
    assert failed == ["log akses val/ sebelum evaluasi hanya memuat run akhir, paling banyak sekali per run (R10)"]

    with pytest.raises(ValueError):
        summarize_final([read_json(runs / r / "eval_val.json") for r in ("r01", "r04")],
                        [read_json(runs / r / "run_summary.json") for r in ("r01", "r04")], 0.01)


def test_make_eval_fixtures(tmp_path):
    mod = load_script("make_fixtures")
    out = tmp_path / "fixtures"
    out.mkdir()
    shutil.copy(REPO_ROOT / "bench" / "fixtures" / "MANIFEST.json", out / "MANIFEST.json")
    y_true = [i % 10 for i in range(50)]
    y_pred = [t if i % 4 else (t + 1) % 10 for i, t in enumerate(y_true)]
    m = compute_metrics(y_true, y_pred)
    ev = {"run_id": "r01", "seed": 0, "lr": 0.01, "weights_sha256": "a" * 64, "weights_epoch": 30, "n_images": 50,
          "class_names": [f"n{i}" for i in range(10)], "files_sha256": "b" * 64, "top1": m["top1"],
          "f1_macro": m["f1_macro"], "confusion_matrix": m["confusion_matrix"], "y_true": y_true, "y_pred": y_pred}
    write_json(tmp_path / "eval_val.json", ev)
    res = mod.make_eval_fixtures(tmp_path / "eval_val.json", out)
    man = read_json(out / "MANIFEST.json")
    assert not man["pending"] and {"preds_ref.json", "metrics_ref.json"} <= set(man["files"])
    assert man["files"]["preds_ref.json"]["sha256"] == sha256_file(out / "preds_ref.json")
    assert read_json(out / "metrics_ref.json")["top1"] == m["top1"] == res["top1"]
    write_json(tmp_path / "eval_val.json", {**ev, "top1": 0.5})
    with pytest.raises(ValueError):
        mod.make_eval_fixtures(tmp_path / "eval_val.json", out)
    write_json(tmp_path / "eval_val.json", {**ev, "seed": 1})
    with pytest.raises(ValueError):
        mod.make_eval_fixtures(tmp_path / "eval_val.json", out)


def teardown_module(module):
    sys.modules.pop("tiny_model_t6", None)
