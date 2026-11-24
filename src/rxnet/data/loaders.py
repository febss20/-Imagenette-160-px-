"""Dataset dan DataLoader (Laporan Algoritma 6.3 baris 8 sampai 13, DAT-07 sampai DAT-10, kontrak 4.2).

Urutan batch dan seed augmentasi di worker ditentukan oleh generator loader latih yang diseed
dari (seed, epoch). Dengan persistent_workers=False, setiap epoch memakai iterator baru sehingga
epoch yang sama memberi urutan dan augmentasi yang sama, termasuk setelah resume.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from rxnet.data.split import load_split, resolve_indices
from rxnet.data.transforms import IMG_SIZE, RESIZE_EVAL, build_eval_transform, build_train_transform


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed generator loader latih untuk satu epoch. Epoch paling banyak 50, jadi tidak bertabrakan."""
    return seed * 1000 + epoch


def default_num_workers() -> int:
    """KEPUTUSAN N-12: min(4, os.cpu_count())."""
    return min(4, os.cpu_count() or 1)


def build_datasets(data_root, split_file, img_size: int = IMG_SIZE, resize_eval: int = RESIZE_EVAL) -> dict:
    """Subset latih (transformasi latih) dan subset validasi internal (transformasi eval).

    img_size dan resize_eval hanya diubah untuk tes CPU yang ringan. Run resmi memakai 128 dan 146.
    """
    data_root = Path(data_root)
    split = load_split(split_file)
    base_train = ImageFolder(data_root / "train", transform=build_train_transform(img_size))
    base_eval = ImageFolder(data_root / "train", transform=build_eval_transform(img_size, resize_eval))
    if base_train.class_to_idx != split["class_to_idx"]:
        raise ValueError("class_to_idx dataset berbeda dengan berkas split")
    train_idx, val_idx = resolve_indices(split, base_train, data_root)
    return {"train": Subset(base_train, train_idx), "val_internal": Subset(base_eval, val_idx)}


def build_loaders(data_root, split_file, batch_size: int, seed: int,
                  num_workers: int | None = None, epoch: int = 0,
                  persistent_workers: bool = False, img_size: int = IMG_SIZE,
                  resize_eval: int = RESIZE_EVAL) -> dict[str, DataLoader]:
    """Loader latih (acak, drop_last) dan loader validasi internal (tidak acak)."""
    nw = default_num_workers() if num_workers is None else num_workers
    ds = build_datasets(data_root, split_file, img_size, resize_eval)
    generator = torch.Generator()
    generator.manual_seed(epoch_seed(seed, epoch))
    pin = torch.cuda.is_available()
    train = DataLoader(ds["train"], batch_size=batch_size, shuffle=True, drop_last=True,
                       num_workers=nw, pin_memory=pin, generator=generator,
                       persistent_workers=persistent_workers and nw > 0)
    val = DataLoader(ds["val_internal"], batch_size=batch_size, shuffle=False, drop_last=False,
                     num_workers=nw, pin_memory=pin)
    return {"train": train, "val_internal": val}


def set_loader_epoch(loader: DataLoader, seed: int, epoch: int) -> None:
    """Seed ulang generator loader latih di awal setiap epoch (epoch mulai dari 1)."""
    loader.generator.manual_seed(epoch_seed(seed, epoch))


def build_test_loader(data_root, batch_size: int = 64, num_workers: int | None = None) -> DataLoader:
    """Loader val/ untuk evaluasi akhir saja (DAT-04). Hanya dipanggil oleh rxnet.evaluation.final_eval."""
    nw = default_num_workers() if num_workers is None else num_workers
    ds = ImageFolder(Path(data_root) / "val", transform=build_eval_transform())
    return DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=nw, pin_memory=torch.cuda.is_available())


def fixed_batch(data_root, split_file, n: int = 64) -> dict:
    """n gambar latih dengan transformasi eval (fixture fixed_batch.pt, 4.7).

    Gambar diambil bergiliran per kelas menurut urutan split["train_files"]: gambar pertama kelas 0,
    gambar pertama kelas 1, dan seterusnya, lalu gambar kedua tiap kelas. Untuk n = 64 dan 10 kelas,
    kelas 0 sampai 3 mendapat 7 gambar dan kelas 4 sampai 9 mendapat 6 gambar. Cara ini dipakai karena
    64 gambar pertama daftar latih semuanya berasal dari kelas 0.
    Hasil: {"x": [n,3,128,128], "y": [n], "files": list[str]} dalam urutan bergiliran tersebut.
    """
    data_root = Path(data_root)
    split = load_split(split_file)
    ds = ImageFolder(data_root / "train", transform=build_eval_transform())
    if ds.class_to_idx != split["class_to_idx"]:
        raise ValueError("class_to_idx dataset berbeda dengan berkas split")
    train_idx, _ = resolve_indices(split, ds, data_root)
    by_class: dict[int, list[int]] = {}
    for pos, i in enumerate(train_idx):
        by_class.setdefault(ds.targets[i], []).append(pos)
    order: list[int] = []
    depth = 0
    while len(order) < n:
        added = False
        for c in sorted(by_class):
            if depth < len(by_class[c]) and len(order) < n:
                order.append(by_class[c][depth])
                added = True
        if not added:
            raise ValueError(f"daftar latih kurang dari {n} gambar")
        depth += 1
    items = [ds[train_idx[pos]] for pos in order]
    return {
        "x": torch.stack([t for t, _ in items]),
        "y": torch.tensor([label for _, label in items], dtype=torch.int64),
        "files": [split["train_files"][pos] for pos in order],
    }
