"""Tes modul rxnet.data (RENCANA_IMPLEMENTASI Tahap 1). Data sintetis kecil, kecuali tes bertanda data asli."""

import math
import random
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

from rxnet.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    build_loaders,
    build_test_loader,
    build_train_transform,
    load_split,
    make_stratified_split,
    resolve_indices,
    save_split,
    set_loader_epoch,
    verify_split,
)
from rxnet.data import split as split_mod

CLASS_SIZES = {"n001": 23, "n002": 17, "n003": 20}
VAL_SIZES = {"n001": 4, "n002": 3, "n003": 5}


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("imagenette_fake")
    rng = random.Random(0)
    for split, sizes in (("train", CLASS_SIZES), ("val", VAL_SIZES)):
        for cls, n in sizes.items():
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                w, h = rng.choice([(160, 213), (240, 160), (160, 160)])
                color = tuple(rng.randrange(256) for _ in range(3))
                Image.new("RGB", (w, h), color).save(d / f"{cls}_{i:03d}.JPEG")
    return root


@pytest.fixture(scope="module")
def fake_split(fake_root, tmp_path_factory) -> Path:
    ds = ImageFolder(fake_root / "train")
    tr, va = make_stratified_split(ds.targets, 0.1, 0)
    path = tmp_path_factory.mktemp("splits") / "split.json"
    save_split(path, ds, fake_root, tr, va, seed=0, val_frac=0.1)
    return path


def test_constants_match_report():
    assert (split_mod.EXPECTED_N_TOTAL, split_mod.EXPECTED_N_TRAIN, split_mod.EXPECTED_N_VAL) == (9469, 8522, 947)
    assert IMAGENET_MEAN == (0.485, 0.456, 0.406)
    assert IMAGENET_STD == (0.229, 0.224, 0.225)


def test_split_sizes_disjoint_stratified(fake_root):
    ds = ImageFolder(fake_root / "train")
    n = len(ds)
    tr, va = make_stratified_split(ds.targets, 0.1, 0)
    assert len(va) == math.ceil(0.1 * n) and len(tr) == n - len(va)
    assert not set(tr) & set(va) and set(tr) | set(va) == set(range(n))
    for k, cls in enumerate(ds.classes):
        n_c = CLASS_SIZES[cls]
        v_c = sum(1 for i in va if ds.targets[i] == k)
        assert abs(v_c - 0.1 * n_c) <= 1


def test_split_is_deterministic(fake_root):
    ds = ImageFolder(fake_root / "train")
    assert make_stratified_split(ds.targets, 0.1, 0) == make_stratified_split(ds.targets, 0.1, 0)
    assert make_stratified_split(ds.targets, 0.1, 0) != make_stratified_split(ds.targets, 0.1, 1)


def test_saved_split_verifies(fake_root, fake_split):
    ds = ImageFolder(fake_root / "train")
    split = load_split(fake_split)
    assert all(p.startswith("train/") for p in split["train_files"] + split["val_files"])
    checks = verify_split(split, ds, fake_root, expected_train=54, expected_val=6)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert {k: v["total"] for k, v in split["per_class"].items()} == CLASS_SIZES


def test_verify_detects_overlap(fake_root, fake_split):
    ds = ImageFolder(fake_root / "train")
    split = load_split(fake_split)
    split["train_files"] = split["train_files"] + split["val_files"][:1]
    failed = {c["name"] for c in verify_split(split, ds, fake_root, 54, 6) if not c["ok"]}
    assert "irisan latih dan validasi kosong" in failed
    assert "sha256 daftar latih cocok" in failed


def test_resolve_indices_rejects_unknown_path(fake_root, fake_split):
    ds = ImageFolder(fake_root / "train")
    split = load_split(fake_split)
    split["val_files"] = split["val_files"] + ["train/n001/tidak_ada.JPEG"]
    with pytest.raises(ValueError):
        resolve_indices(split, ds, fake_root)


def test_transforms_shape_and_determinism(fake_root):
    img = Image.open(next((fake_root / "val" / "n001").iterdir())).convert("RGB")
    ev = build_eval_transform()
    a, b = ev(img), ev(img)
    assert a.shape == (3, 128, 128) and a.dtype == torch.float32
    assert torch.equal(a, b)
    t = build_train_transform()(img)
    assert t.shape == (3, 128, 128) and t.dtype == torch.float32


def test_loaders_lengths_and_batches(fake_root, fake_split):
    loaders = build_loaders(fake_root, fake_split, batch_size=8, seed=0, num_workers=0)
    assert len(loaders["train"].dataset) == 54 and len(loaders["val_internal"].dataset) == 6
    assert len(loaders["train"]) == 54 // 8
    assert len(loaders["val_internal"]) == math.ceil(6 / 8)
    x, y = next(iter(loaders["train"]))
    assert x.shape == (8, 3, 128, 128) and x.dtype == torch.float32
    assert y.shape == (8,) and y.dtype == torch.int64
    assert sum(len(yb) for _, yb in loaders["train"]) == 48


def test_epoch_seed_controls_order(fake_root, fake_split):
    loader = build_loaders(fake_root, fake_split, batch_size=8, seed=0, num_workers=0)["train"]

    def labels_for(epoch):
        set_loader_epoch(loader, seed=0, epoch=epoch)
        return [yb.tolist() for _, yb in loader]

    assert labels_for(3) == labels_for(3)
    assert labels_for(3) != labels_for(4)


def test_epoch_seed_controls_augmentation_with_workers(fake_root, fake_split):
    loader = build_loaders(fake_root, fake_split, batch_size=8, seed=0, num_workers=2)["train"]
    set_loader_epoch(loader, seed=0, epoch=1)
    x1, _ = next(iter(loader))
    set_loader_epoch(loader, seed=0, epoch=1)
    x2, _ = next(iter(loader))
    assert torch.equal(x1, x2)


def test_test_loader_uses_val_folder(fake_root):
    loader = build_test_loader(fake_root, batch_size=4, num_workers=0)
    assert len(loader.dataset) == sum(VAL_SIZES.values())
    assert len(loader) == math.ceil(12 / 4)


REAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "imagenette2-160"
CANONICAL_SPLIT = Path(__file__).resolve().parents[1] / "splits" / "split_seed0.json"


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="data asli tidak ada di data/imagenette2-160")
def test_canonical_split_on_real_data():
    ds = ImageFolder(REAL_ROOT / "train")
    split = load_split(CANONICAL_SPLIT)
    checks = verify_split(split, ds, REAL_ROOT)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    tr, va = make_stratified_split(ds.targets, 0.1, 0)
    files = [Path(p).relative_to(REAL_ROOT).as_posix() for p, _ in ds.samples]
    assert [files[i] for i in va] == split["val_files"]
