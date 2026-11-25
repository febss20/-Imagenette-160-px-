"""Tes fixture pembanding dan skrip uji kewarasan (RENCANA_IMPLEMENTASI Tahap 3, 4.7)."""

import collections
from pathlib import Path

import pytest
import torch
from conftest import REPO_ROOT, build_fake_imagenette, load_script
from torchvision.datasets import ImageFolder

from rxnet.common.io import read_json
from rxnet.data import fixed_batch, make_stratified_split, save_split
from rxnet.model import resnext50_32x4d
from rxnet.train import lr_at_epoch

FIXTURES = REPO_ROOT / "bench" / "fixtures"
MANIFEST = FIXTURES / "MANIFEST.json"


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    sizes = {f"n{i:03d}": 12 for i in range(10)}
    root = build_fake_imagenette(tmp_path_factory.mktemp("fake_fix"), sizes, {k: 2 for k in sizes})
    ds = ImageFolder(root / "train")
    tr, va = make_stratified_split(ds.targets, 0.1, 0)
    split = root / "split.json"
    save_split(split, ds, root, tr, va, seed=0, val_frac=0.1)
    return root, split


def test_fixed_batch_is_round_robin_over_classes(fake):
    root, split = fake
    fb = fixed_batch(root, split, 64)
    y = fb["y"].tolist()
    assert fb["x"].shape == (64, 3, 128, 128) and fb["x"].dtype == torch.float32
    assert y[:20] == list(range(10)) * 2
    assert collections.Counter(y) == {**{c: 7 for c in range(4)}, **{c: 6 for c in range(4, 10)}}
    assert len(set(fb["files"])) == 64
    assert torch.equal(fixed_batch(root, split, 64)["x"], fb["x"])


def test_fixed_batch_rejects_too_large_n(fake):
    root, split = fake
    with pytest.raises(ValueError):
        fixed_batch(root, split, 10_000)


def test_overfit_run_on_tiny_batch(fake):
    root, split = fake
    mod = load_script("sanity_overfit")
    batch = fixed_batch(root, split, 10)
    res = mod.run(batch, "cpu", "resnext26_32x4d", lr=0.01, max_updates=60, loss_target=0.05)
    assert res["ok_finite"] and res["ok_success"], res["losses"][-5:]
    assert res["updates_before_success"] == res["success_forward"] - 1


def test_lr_schedule_ref_matches_formula():
    mod = load_script("make_fixtures")
    ref = mod.lr_schedule_ref()["values"]
    for e_str, by_lr in ref.items():
        for lr_str, values in by_lr.items():
            e, lr0 = int(e_str), float(lr_str)
            assert len(values) == e
            assert all(abs(v - lr_at_epoch(lr0, k + 1, e)) < 1e-12 for k, v in enumerate(values))


@pytest.mark.skipif(not MANIFEST.exists(), reason="fixture belum dibuat")
def test_committed_fixture_json_matches_manifest():
    manifest = read_json(MANIFEST)
    from rxnet.common.io import sha256_file
    for name in ("split_seed0.json", "lr_schedule_ref.json", "complexity_ref.json"):
        assert sha256_file(FIXTURES / name) == manifest["files"][name]["sha256"], name
    assert sha256_file(FIXTURES / "split_seed0.json") == sha256_file(REPO_ROOT / "splits" / "split_seed0.json")
    cx = read_json(FIXTURES / "complexity_ref.json")
    assert cx["resnext50_32x4d"]["params_total"] == 23_000_394
    assert cx["resnext50_32x4d"]["macs_total"] == 1_380_732_928
    later = {"preds_ref.json", "metrics_ref.json"}
    if later <= set(manifest["files"]):
        assert not manifest.get("pending")
        for name in later:
            assert sha256_file(FIXTURES / name) == manifest["files"][name]["sha256"], name
        from rxnet.evaluation import compute_metrics
        preds = read_json(FIXTURES / "preds_ref.json")
        ref = read_json(FIXTURES / "metrics_ref.json")
        m = compute_metrics(preds["y_true"], preds["y_pred"])
        assert preds["seed"] == 0 and preds["n_images"] == 3925 == len(preds["y_true"])
        assert m["top1"] == ref["top1"] and m["confusion_matrix"] == ref["confusion_matrix"]
        assert abs(m["f1_macro"] - ref["f1_macro"]) < 1e-12
    else:
        assert set(manifest["pending"]) == later


@pytest.mark.skipif(not (FIXTURES / "init_state_seed0.pt").exists(), reason="fixture .pt tidak ada di laptop ini")
def test_pt_fixtures_reproduce():
    manifest = read_json(MANIFEST)
    from rxnet.common.io import sha256_file
    for name, meta in manifest["files"].items():
        assert sha256_file(FIXTURES / name) == meta["sha256"], name
    torch.manual_seed(0)
    model = resnext50_32x4d(10)
    ref = torch.load(FIXTURES / "init_state_seed0.pt", weights_only=True)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in ref.items())
    x = torch.load(FIXTURES / "fixed_input.pt", weights_only=True)
    assert torch.equal(x, torch.randn(4, 3, 128, 128, generator=torch.Generator().manual_seed(0)))
    with torch.no_grad():
        logits = model.eval()(x)
    assert (logits - torch.load(FIXTURES / "logits_ref.pt", weights_only=True)).abs().max().item() < 1e-6
    fb = torch.load(FIXTURES / "fixed_batch.pt", weights_only=True)
    assert collections.Counter(fb["y"].tolist())[0] == 7 and fb["x"].shape == (64, 3, 128, 128)
    sgd = torch.load(FIXTURES / "sgd_step_ref.pt", weights_only=True)
    assert sgd["lr"] == 0.05 and len(sgd["loss"]) == 2
    assert not torch.equal(sgd["step1"]["stem.conv.weight"], ref["stem.conv.weight"])


def test_checkpoint_estimate_matches_appendix():
    mod = load_script("sanity_50batch")
    assert mod.ckpt_tensor_bytes_estimate(resnext50_32x4d(10)) == 184_276_472
    assert Path(mod.__file__).name == "sanity_50batch.py"
