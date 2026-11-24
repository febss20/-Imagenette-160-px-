"""Cek semua kriteria Tahap 1 pada data asli (RENCANA_IMPLEMENTASI Bagian 5, Tahap 1).

Pemakaian:
    python scripts/check_data.py --data-root data/imagenette2-160 --split-file splits/split_seed0.json \
        --out results/data_check_tahap1.json

Kode keluar 0 bila semua cek lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from rxnet.common.io import write_json
from rxnet.data.loaders import build_loaders, build_test_loader, default_num_workers, set_loader_epoch
from rxnet.data.split import build_split_record, load_split, make_stratified_split, verify_split
from rxnet.data.transforms import build_eval_transform

# Laporan Subbab 6.5.1 dan Tabel 6.5: langkah latih per epoch dengan drop_last.
EXPECTED_TRAIN_STEPS = {32: 266, 64: 133, 128: 66}
# Hitungan: ceil(947 / 64) dan ceil(3.925 / 64).
EXPECTED_VAL_BATCHES_B64 = math.ceil(947 / 64)
EXPECTED_TEST_BATCHES_B64 = math.ceil(3925 / 64)
BASE_BATCH = 64
NUM_CLASSES = 10


def run(data_root: Path, split_file: Path, num_workers: int) -> dict:
    checks: list[dict] = []

    def add(name, expected, actual):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": expected == actual})

    split = load_split(split_file)
    ds_train = ImageFolder(data_root / "train")
    ds_val = ImageFolder(data_root / "val")
    checks += verify_split(split, ds_train, data_root)

    tr_idx, va_idx = make_stratified_split(ds_train.targets, split["val_frac"], split["seed"])
    redo = build_split_record(ds_train, data_root, tr_idx, va_idx, split["seed"], split["val_frac"])
    add("split hasil ulang identik (sha256 latih)", split["sha256_train_files"], redo["sha256_train_files"])
    add("split hasil ulang identik (sha256 validasi)", split["sha256_val_files"], redo["sha256_val_files"])
    add("class_to_idx train/ dan val/ sama", True, ds_train.class_to_idx == ds_val.class_to_idx)
    add("jumlah per kelas tercatat di split", NUM_CLASSES, len(split["per_class"]))

    for b, steps in EXPECTED_TRAIN_STEPS.items():
        loaders = build_loaders(data_root, split_file, b, seed=0, num_workers=num_workers)
        add(f"len(loader_latih) B={b}", steps, len(loaders["train"]))
        if b == BASE_BATCH:
            add("len(loader_valid) B=64", EXPECTED_VAL_BATCHES_B64, len(loaders["val_internal"]))
            base = loaders
    test_loader = build_test_loader(data_root, BASE_BATCH, num_workers=num_workers)
    add("len(loader_uji) B=64", EXPECTED_TEST_BATCHES_B64, len(test_loader))
    add("jumlah gambar loader_uji", 3925, len(test_loader.dataset))

    set_loader_epoch(base["train"], seed=0, epoch=1)
    x, y = next(iter(base["train"]))
    add("bentuk X batch latih", [BASE_BATCH, 3, 128, 128], list(x.shape))
    add("dtype X batch latih", "torch.float32", str(x.dtype))
    add("bentuk y batch latih", [BASE_BATCH], list(y.shape))
    add("dtype y batch latih", "torch.int64", str(y.dtype))
    add("label di rentang 0 sampai 9", True, bool(y.min() >= 0 and y.max() <= NUM_CLASSES - 1))

    xv, yv = next(iter(base["val_internal"]))
    add("bentuk X batch validasi", [BASE_BATCH, 3, 128, 128], list(xv.shape))

    set_loader_epoch(base["train"], seed=0, epoch=1)
    x_again, y_again = next(iter(base["train"]))
    add("epoch sama memberi batch pertama identik", True, bool(torch.equal(x, x_again) and torch.equal(y, y_again)))
    set_loader_epoch(base["train"], seed=0, epoch=2)
    x2, _ = next(iter(base["train"]))
    add("epoch berbeda memberi batch pertama berbeda", True, not torch.equal(x, x2))

    tf = build_eval_transform()
    img, _ = ds_val[0]
    add("transformasi eval deterministik", True, bool(torch.equal(tf(img), tf(img))))

    return {
        "ok": all(c["ok"] for c in checks),
        "num_workers": num_workers,
        "torch": torch.__version__,
        "split_file": str(split_file),
        "sha256_train_files": split["sha256_train_files"],
        "sha256_val_files": split["sha256_val_files"],
        "per_class": split["per_class"],
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cek kriteria Tahap 1")
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-file", default="splits/split_seed0.json")
    p.add_argument("--out")
    p.add_argument("--num-workers", type=int, default=None)
    a = p.parse_args(argv)
    nw = default_num_workers() if a.num_workers is None else a.num_workers

    report = run(Path(a.data_root), Path(a.split_file), nw)
    for c in report["checks"]:
        status = "LULUS" if c["ok"] else "GAGAL"
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
