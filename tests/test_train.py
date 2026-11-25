"""Tes modul rxnet.train (RENCANA_IMPLEMENTASI Tahap 3). Semua di CPU dengan data sintetis kecil."""

import copy
import math
import random

import numpy as np
import pytest
import torch
from conftest import build_fake_imagenette
from torch import nn
from torchvision.datasets import ImageFolder

from rxnet.common.io import read_csv_rows, read_json
from rxnet.data import make_stratified_split, save_split
from rxnet.model import resnext26_32x4d
from rxnet.train import (
    LOG_FIELDS,
    build_optimizer,
    build_scheduler,
    config_sha256,
    evaluate_loader,
    get_rng_state,
    load_checkpoint,
    lr_at_epoch,
    run_training,
    save_checkpoint,
    set_rng_state,
    set_seed,
    train_one_epoch,
)

# ---------- jadwal lr (TRN-03, TEMUAN-09) ----------


@pytest.mark.parametrize("epochs", [15, 30, 50])
@pytest.mark.parametrize("lr0", [0.01, 0.05, 0.1])
def test_lr_at_epoch_matches_cosine_annealing(epochs, lr0):
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=lr0, momentum=0.9)
    sched = build_scheduler(opt, epochs)
    for e in range(1, epochs + 1):
        assert abs(opt.param_groups[0]["lr"] - lr_at_epoch(lr0, e, epochs)) < 1e-12, e
        opt.step()
        sched.step()


def test_lr_factor_values_from_report():
    assert lr_at_epoch(1.0, 1, 30) == 1.0
    assert abs(lr_at_epoch(1.0, 16, 30) - 0.5) < 1e-12
    assert round(lr_at_epoch(1.0, 30, 30), 5) == 0.00274
    with pytest.raises(ValueError):
        lr_at_epoch(0.05, 31, 30)


# ---------- optimizer (TRN-01, N-05) ----------


def test_optimizer_settings_cover_all_params():
    m = resnext26_32x4d(10)
    opt = build_optimizer(m, 0.05)
    (g,) = opt.param_groups
    assert (g["lr"], g["momentum"], g["weight_decay"], g["nesterov"]) == (0.05, 0.9, 5e-4, False)
    assert sum(p.numel() for p in g["params"]) == sum(p.numel() for p in m.parameters())


def test_weight_decay_applies_to_bn():
    # float64 supaya selisih kecil (sekitar 2,5e-5 x gamma) bisa dicek teliti
    m = resnext26_32x4d(10).double()
    bn = m.stages[0][0].bn1
    with torch.no_grad():
        bn.weight.uniform_(0.5, 1.5)
    gamma0 = bn.weight.detach().clone()
    lr, wd = 0.05, 5e-4
    opt = build_optimizer(m, lr)
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.allclose(bn.weight - gamma0, -lr * wd * gamma0, rtol=1e-9, atol=1e-15)
    # langkah kedua: buffer momentum b2 = 0,9 b1 + wd p1
    gamma1 = bn.weight.detach().clone()
    buf2 = 0.9 * wd * gamma0 + wd * gamma1
    opt.step()
    assert torch.allclose(bn.weight - gamma1, -lr * buf2, rtol=1e-9, atol=1e-15)


# ---------- seed dan checkpoint ----------


def test_rng_state_roundtrip_through_checkpoint(tmp_path):
    set_seed(123)
    state = get_rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())
    path = tmp_path / "ck.pt"
    size = save_checkpoint(path, {"model": {}, "optimizer": {}, "scheduler": {}, "epoch": 1,
                                  "rng": state, "config": {"a": 1}, "config_sha256": "x"})
    assert size == path.stat().st_size and not (tmp_path / "ck.pt.tmp").exists()
    random.random(), np.random.rand(), torch.rand(1)
    set_rng_state(load_checkpoint(path)["rng"])
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected


def test_checkpoint_rejects_incomplete_state(tmp_path):
    with pytest.raises(KeyError):
        save_checkpoint(tmp_path / "x.pt", {"model": {}})


# ---------- engine ----------


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory):
    root = build_fake_imagenette(tmp_path_factory.mktemp("fake_train"),
                                 {"n001": 20, "n002": 20, "n003": 20}, {"n001": 3, "n002": 3, "n003": 3})
    ds = ImageFolder(root / "train")
    tr, va = make_stratified_split(ds.targets, 0.1, 0)
    split = root / "split.json"
    save_split(split, ds, root, tr, va, seed=0, val_frac=0.1)
    return root, split


def small_cfg(root, split, out_dir, **over):
    cfg = {
        "run_id": "uji", "stage": "uji", "arch": "resnext26_32x4d", "num_classes": 10, "lr": 0.05,
        "epochs": 3, "batch_size": 8, "seed": 0,
        "optimizer": {"name": "sgd", "momentum": 0.9, "weight_decay": 0.0005, "nesterov": False},
        "scheduler": {"name": "cosine", "t_max": 3, "eta_min": 0.0, "step": "per_epoch"},
        "data": {"root": str(root), "split_file": str(split), "img_size": 64, "resize_eval": 73,
                 "num_workers": 0},
        "precision": "fp32", "device": "cpu", "out_dir": str(out_dir),
    }
    cfg.update(over)
    return cfg


def test_engine_outputs(fake_data):
    from rxnet.data import build_loaders
    root, split = fake_data
    loaders = build_loaders(root, split, 8, 0, num_workers=0, img_size=64, resize_eval=73)
    set_seed(0)
    m = resnext26_32x4d(10)
    opt = build_optimizer(m, 0.05)
    tr = train_one_epoch(m, loaders["train"], opt, "cpu")
    assert tr["steps"] == 54 // 8 and not tr["diverged"] and math.isfinite(tr["loss"]) and 0 <= tr["acc"] <= 1
    assert m.training
    va = evaluate_loader(m, loaders["val_internal"], "cpu")
    assert len(va["y_true"]) == len(va["y_pred"]) == 6 and not m.training
    assert va["acc"] == sum(a == b for a, b in zip(va["y_true"], va["y_pred"])) / 6


def test_engine_detects_divergence(fake_data):
    from rxnet.data import build_loaders
    root, split = fake_data
    loader = build_loaders(root, split, 8, 0, num_workers=0, img_size=64, resize_eval=73)["train"]
    m = resnext26_32x4d(10)
    with torch.no_grad():
        m.fc.weight.fill_(float("nan"))
    tr = train_one_epoch(m, loader, build_optimizer(m, 0.05), "cpu")
    assert tr["diverged"] and tr["steps"] == 0


# ---------- runner dan resume ----------


def test_config_sha_ignores_runtime_keys(fake_data, tmp_path):
    root, split = fake_data
    a = small_cfg(root, split, tmp_path / "a")
    b = copy.deepcopy(a)
    b["out_dir"], b["data"]["root"], b["data"]["num_workers"], b["device"] = "lain", "lain", 4, "cuda"
    assert config_sha256(a) == config_sha256(b)
    b["lr"] = 0.1
    assert config_sha256(a) != config_sha256(b)


def test_config_validation(fake_data, tmp_path):
    root, split = fake_data
    with pytest.raises(ValueError):
        run_training(small_cfg(root, split, tmp_path / "x", lr=None))
    bad = small_cfg(root, split, tmp_path / "y")
    bad["scheduler"]["t_max"] = 2
    with pytest.raises(ValueError):
        run_training(bad)


@pytest.fixture(scope="module")
def full_run(fake_data, tmp_path_factory):
    root, split = fake_data
    out = tmp_path_factory.mktemp("run_penuh")
    summary = run_training(small_cfg(root, split, out), log=lambda *_: None)
    return out, summary


def test_full_run_outputs(full_run):
    out, s = full_run
    assert s["status"] == "selesai" and s["epochs_done"] == 3 and s["time"]["n_resume"] == 0
    rows = read_csv_rows(out / "epoch_log.csv")
    assert list(rows[0].keys()) == LOG_FIELDS
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    assert all(int(r["train_steps"]) == 6 for r in rows)
    for r in rows:
        assert abs(float(r["lr"]) - lr_at_epoch(0.05, int(r["epoch"]), 3)) < 1e-12
        assert abs(float(r["t_epoch_s"]) - float(r["t_train_s"]) - float(r["t_val_s"])) < 1e-9
    assert s["lr_max_abs_diff"] < 1e-12
    assert (out / "weights_final.pt").exists() and len(s["weights_sha256"]) == 64
    assert read_json(out / "run_summary.json")["status"] == "selesai"
    assert s["final"]["val_acc"] == float(rows[-1]["val_acc"])
    sd = torch.load(out / "weights_final.pt", weights_only=True)
    assert "stem.conv.weight" in sd and "optimizer" not in sd


def test_finished_run_is_not_rerun(full_run, fake_data):
    out, s = full_run
    root, split = fake_data
    again = run_training(small_cfg(root, split, out), log=lambda *_: None)
    assert again["updated_utc"] == s["updated_utc"]


def test_resume_matches_uninterrupted_run(full_run, fake_data, tmp_path):
    out_full, s_full = full_run
    root, split = fake_data
    cfg = small_cfg(root, split, tmp_path)
    s1 = run_training(cfg, stop_after=2, log=lambda *_: None)
    assert s1["status"] == "terputus" and s1["epochs_done"] == 2
    ck = load_checkpoint(tmp_path / "ckpt_last.pt")
    assert ck["epoch"] == 2
    assert all("momentum_buffer" in v for v in ck["optimizer"]["state"].values())
    assert len(ck["optimizer"]["state"]) == sum(1 for _ in resnext26_32x4d(10).parameters())
    assert abs(ck["scheduler"]["_last_lr"][0] - lr_at_epoch(0.05, 3, 3)) < 1e-12

    # Simulasi sesi putus setelah baris log epoch 3 ditulis tetapi sebelum checkpoint tersimpan.
    from rxnet.common.io import append_csv_row
    append_csv_row(tmp_path / "epoch_log.csv", LOG_FIELDS, {"run_id": "uji", "epoch": 3, "lr": "0.1"})

    s2 = run_training(cfg, log=lambda *_: None)
    assert s2["status"] == "selesai" and s2["epochs_done"] == 3 and s2["time"]["n_resume"] == 1
    assert [x["start_epoch"] for x in s2["sessions"]] == [1, 3]
    rows = read_csv_rows(tmp_path / "epoch_log.csv")
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    assert abs(float(rows[2]["lr"]) - lr_at_epoch(0.05, 3, 3)) < 1e-12

    full_rows = read_csv_rows(out_full / "epoch_log.csv")
    for a, b in zip(rows, full_rows):
        for k in ("lr", "train_loss", "train_acc", "val_loss", "val_acc"):
            assert a[k] == b[k], (a["epoch"], k)
    wa = torch.load(tmp_path / "weights_final.pt", weights_only=True)
    wb = torch.load(out_full / "weights_final.pt", weights_only=True)
    assert all(torch.equal(wa[k], wb[k]) for k in wb)
    assert s2["weights_sha256"] == s_full["weights_sha256"]


def test_resume_rejects_changed_config(fake_data, tmp_path):
    root, split = fake_data
    run_training(small_cfg(root, split, tmp_path), stop_after=1, log=lambda *_: None)
    with pytest.raises(ValueError):
        run_training(small_cfg(root, split, tmp_path, lr=0.1), log=lambda *_: None)


def test_divergent_run_status(fake_data, tmp_path):
    root, split = fake_data
    s = run_training(small_cfg(root, split, tmp_path, lr=float("nan")), log=lambda *_: None)
    assert s["status"] == "divergen" and s["weights_sha256"] is None
    assert not (tmp_path / "weights_final.pt").exists()
