"""Tes config run, train.py, dan seleksi lr* (RENCANA_IMPLEMENTASI Tahap 5, PRT-01, N-06, R6, R10, R14)."""

import json
import math

import pytest
from conftest import REPO_ROOT, build_fake_imagenette, load_script
from torchvision.datasets import ImageFolder

from rxnet.ablation import RUN_PLAN, make_run_configs, run_config, select_lr
from rxnet.common.io import read_json, sha256_file, write_csv_rows, write_json
from rxnet.data import make_stratified_split, save_split
from rxnet.train import LOG_FIELDS, config_sha256, validate_config

BASE = read_json(REPO_ROOT / "configs" / "base.json")


def test_make_run_configs_without_lr_star(tmp_path):
    paths = make_run_configs(None, BASE, tmp_path)
    assert [p.split("\\")[-1].split("/")[-1] for p in paths] == ["r01.json", "r02.json", "r03.json"]
    for path, lr in zip(paths, (0.01, 0.05, 0.1)):
        cfg = read_json(path)
        validate_config(cfg)
        assert cfg["lr"] == lr and cfg["seed"] == 0 and cfg["batch_size"] == 64 and cfg["epochs"] == 30
        assert cfg["scheduler"]["t_max"] == 30 and "_catatan" not in cfg
        assert cfg["out_dir"].endswith("/imagenette_rx/runs/" + cfg["run_id"])
    assert make_run_configs(None, BASE, tmp_path) == paths
    cfg = read_json(paths[1])
    cfg["lr"] = 0.02
    write_json(paths[1], cfg)
    with pytest.raises(ValueError):
        make_run_configs(None, BASE, tmp_path)


def test_make_run_configs_with_lr_star(tmp_path):
    first = make_run_configs(None, BASE, tmp_path)
    before = [read_json(p) for p in first]
    paths = make_run_configs(0.05, BASE, tmp_path)
    assert len(paths) == 9 and [read_json(p) for p in paths[:3]] == before
    cfgs = {read_json(p)["run_id"]: read_json(p) for p in paths}
    assert cfgs["r04"]["seed"] == 1 and cfgs["r05"]["seed"] == 2 and cfgs["r04"]["lr"] == 0.05
    assert cfgs["r06"]["epochs"] == 15 and cfgs["r06"]["scheduler"]["t_max"] == 15
    assert cfgs["r07"]["epochs"] == 50 and cfgs["r07"]["scheduler"]["t_max"] == 50
    assert cfgs["r08"]["batch_size"] == 32 and cfgs["r09"]["batch_size"] == 128
    for c in cfgs.values():
        validate_config(c)


def test_committed_run_configs_match_generator():
    for run in RUN_PLAN[:3]:
        committed = read_json(REPO_ROOT / "configs" / "runs" / f"{run['run_id']}.json")
        assert committed == run_config(run, BASE, run["lr"])


LR_SELECTION = REPO_ROOT / "results" / "lr_selection.json"


@pytest.mark.skipif(not LR_SELECTION.exists(), reason="lr_selection.json belum ada")
def test_committed_r04_to_r09_use_lr_star_from_selection():
    sel = read_json(LR_SELECTION)
    assert sel["ok"] is True and sel["lr_star"] in (0.01, 0.05, 0.1)
    for run in RUN_PLAN[3:]:
        committed = read_json(REPO_ROOT / "configs" / "runs" / f"{run['run_id']}.json")
        assert committed == run_config(run, BASE, sel["lr_star"])
        assert committed["lr"] == sel["lr_star"] and committed["scheduler"]["t_max"] == committed["epochs"]


def summ(rid, lr, acc, loss, status="selesai", epochs_done=30):
    return {"run_id": rid, "lr": lr, "seed": 0, "status": status, "epochs": 30, "epochs_done": epochs_done,
            "final": {"val_acc": acc, "val_loss": loss}, "weights_sha256": "x" if status == "selesai" else None}


def test_select_lr_argmax():
    r = select_lr([summ("r01", 0.01, 0.80, 0.6), summ("r02", 0.05, 0.85, 0.5), summ("r03", 0.1, 0.83, 0.4)])
    assert r["lr_star"] == 0.05 and r["run_id"] == "r02" and r["tie_break_used"] is None


def test_select_lr_tie_on_acc_uses_loss_then_lr():
    r = select_lr([summ("r01", 0.01, 0.85, 0.6), summ("r02", 0.05, 0.85, 0.5), summ("r03", 0.1, 0.80, 0.4)])
    assert r["lr_star"] == 0.05 and r["tie_break_used"] == "val_loss"
    r = select_lr([summ("r01", 0.01, 0.85, 0.5), summ("r02", 0.05, 0.85, 0.5), summ("r03", 0.1, 0.80, 0.4)])
    assert r["lr_star"] == 0.01 and r["tie_break_used"] == "lr"


def test_select_lr_excludes_divergent():
    r = select_lr([summ("r01", 0.01, 0.80, 0.6), summ("r02", 0.05, 0.82, 0.5),
                   summ("r03", 0.1, math.nan, math.nan, status="divergen", epochs_done=3)])
    assert r["lr_star"] == 0.05 and r["excluded"] == ["r03"]
    with pytest.raises(ValueError):
        select_lr([summ("r01", 0.01, 0.8, 0.6, status="terputus", epochs_done=12)])
    with pytest.raises(ValueError):
        select_lr([summ("r01", 0.01, math.nan, math.nan, status="divergen", epochs_done=1)])


@pytest.fixture()
def fake(tmp_path):
    sizes = {f"n{i:03d}": 5 for i in range(10)}
    root = build_fake_imagenette(tmp_path / "data", sizes, {k: 1 for k in sizes})
    ds = ImageFolder(root / "train")
    tr, va = make_stratified_split(ds.targets, 0.2, 0)
    split = root / "split.json"
    save_split(split, ds, root, tr, va, seed=0, val_frac=0.2)
    return root, split


def test_train_script_refuses_dirty_tree_then_runs_with_allow_dirty(fake, tmp_path, monkeypatch):
    root, split = fake
    mod = load_script("train")
    cfg = run_config(RUN_PLAN[1], BASE, 0.05, runs_root=str(tmp_path / "runs"))
    cfg.update({"arch": "resnext26_32x4d", "epochs": 2, "batch_size": 8})
    cfg["scheduler"]["t_max"] = 2
    cfg["data"].update({"root": str(root), "split_file": str(split), "img_size": 64, "resize_eval": 73,
                        "num_workers": 0})
    cfg_path = tmp_path / "r02.json"
    write_json(cfg_path, cfg)
    monkeypatch.chdir(tmp_path)
    not_repo = tmp_path / "bukan_repo"
    not_repo.mkdir()
    args = ["--config", str(cfg_path), "--repo-dir", str(not_repo), "--device", "cpu"]
    assert mod.main(args) == 3
    assert not (tmp_path / "runs" / "r02").exists()
    assert mod.main(args + ["--allow-dirty"]) == 0
    s = read_json(tmp_path / "runs" / "r02" / "run_summary.json")
    assert s["status"] == "selesai" and s["epochs_done"] == 2 and s["git"]["clean"] is None
    assert (tmp_path / "runs" / "r02" / "weights_final.pt").exists()
    assert mod.main(args + ["--allow-dirty"]) == 0


def fabricate_run(runs, plan, acc, loss, status="selesai"):
    d = runs / plan["run_id"]
    d.mkdir(parents=True)
    cfg = run_config(plan, BASE, plan["lr"], runs_root=str(runs))
    sha = config_sha256(cfg)
    write_json(d / "config.json", {**cfg, "config_sha256": sha})
    n = 30 if status == "selesai" else 4
    rows = [{"run_id": plan["run_id"], "epoch": e, "lr": "0.0", "train_loss": "1.0", "train_acc": "0.5",
             "val_loss": repr(loss) if e == n else "1.0", "val_acc": repr(acc) if e == n else "0.5",
             "train_steps": 133, "t_train_s": "40.0", "t_val_s": "2.0", "t_epoch_s": "42.0",
             "gpu_mem_peak_mb": "2800.0", "timestamp_utc": "2026-11-25T00:00:00+00:00"} for e in range(1, n + 1)]
    write_csv_rows(d / "epoch_log.csv", LOG_FIELDS, rows)
    weights = None
    if status == "selesai":
        (d / "weights_final.pt").write_bytes(plan["run_id"].encode())
        weights = sha256_file(d / "weights_final.pt")
    write_json(d / "run_summary.json", {
        "run_id": plan["run_id"], "status": status, "epochs_done": n if status == "selesai" else n - 1,
        "epochs": 30, "lr": plan["lr"], "seed": 0, "batch_size": 64, "arch": "resnext50_32x4d",
        "final": {"val_acc": acc, "val_loss": loss, "train_acc": 0.5, "train_loss": 1.0},
        "config_sha256": sha, "git": {"commit": "abc", "clean": True}, "lr_max_abs_diff": 0.0,
        "weights_sha256": weights})


def test_select_lr_script(tmp_path):
    mod = load_script("select_lr")
    runs = tmp_path / "runs"
    fabricate_run(runs, RUN_PLAN[0], 0.80, 0.6)
    fabricate_run(runs, RUN_PLAN[1], 0.85, 0.5)
    fabricate_run(runs, RUN_PLAN[2], math.nan, math.nan, status="divergen")
    val_log = tmp_path / "val_access_log.jsonl"
    out = tmp_path / "lr_selection.json"
    args = ["--runs-dir", str(runs), "--val-access-log", str(val_log), "--out", str(out)]
    assert mod.main(args) == 0
    r = read_json(out)
    assert r["lr_star"] == 0.05 and r["run_id"] == "r02" and r["excluded"] == ["r03"]
    assert r["val_access_log"] == {"path": str(val_log), "exists": False, "lines": 0}

    val_log.write_text(json.dumps({"run_id": "r02"}) + "\n", encoding="utf-8")
    assert mod.main(args) == 1 and read_json(out)["lr_star"] == 0.05, "seleksi yang lulus tidak boleh ditimpa"
    out.unlink()
    assert mod.main(args) == 1 and read_json(out)["lr_star"] is None
    val_log.unlink()
    out.unlink()

    (runs / "r01" / "weights_final.pt").write_bytes(b"lain")
    assert mod.main(args) == 1
    failed = [c["name"] for c in read_json(out)["checks"] if not c["ok"]]
    assert failed == ["r01: weights_final.pt ada dan sha256 cocok (PRT-02)"]
