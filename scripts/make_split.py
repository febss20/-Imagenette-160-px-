"""Buat berkas split kanonik splits/split_seed0.json (RENCANA_IMPLEMENTASI Tahap 1, DAT-03).

Pemakaian:
    python scripts/make_split.py --data-root data/imagenette2-160
    python scripts/make_split.py --data-root data/imagenette2-160 --check   # hanya bandingkan, tidak menulis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torchvision.datasets import ImageFolder

from rxnet.data.split import build_split_record, load_split, make_stratified_split, save_split


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Buat split berstrata train/ 90:10")
    p.add_argument("--data-root", required=True, help="folder yang berisi train/ dan val/")
    p.add_argument("--out", default="splits/split_seed0.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--check", action="store_true", help="bandingkan dengan berkas --out tanpa menulis")
    a = p.parse_args(argv)

    data_root = Path(a.data_root)
    dataset = ImageFolder(data_root / "train")
    train_idx, val_idx = make_stratified_split(dataset.targets, a.val_frac, a.seed)
    record = build_split_record(dataset, data_root, train_idx, val_idx, a.seed, a.val_frac)
    print(f"latih {record['n_train']}, validasi internal {record['n_val']}, total {record['n_total']}")
    print(f"sha256 latih {record['sha256_train_files']}")
    print(f"sha256 validasi {record['sha256_val_files']}")

    if a.check:
        saved = load_split(a.out)
        same = (saved["sha256_train_files"] == record["sha256_train_files"]
                and saved["sha256_val_files"] == record["sha256_val_files"])
        print(f"[{'LULUS' if same else 'GAGAL'}] split hasil ulang sama dengan {a.out}")
        return 0 if same else 1

    save_split(a.out, dataset, data_root, train_idx, val_idx, a.seed, a.val_frac)
    print(f"split ditulis ke {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
