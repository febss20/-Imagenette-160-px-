"""Pemisahan berstrata train/ menjadi latih dan validasi internal.

Sumber: Laporan Subbab 6.5.1 dan Algoritma 6.3 baris 3 (DAT-03), metode konkret KEPUTUSAN N-04,
format berkas RENCANA_IMPLEMENTASI Bagian 4.8.1.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

from rxnet.common.io import read_json, write_json

# Laporan Subbab 6.5.1: 9.469 gambar train/ dipisah 90:10 menjadi 8.522 dan 947.
EXPECTED_N_TOTAL = 9469
EXPECTED_N_TRAIN = 8522
EXPECTED_N_VAL = 947

SPLIT_VERSION = 1
METHOD = "sklearn.model_selection.train_test_split(stratify=labels, random_state=seed, shuffle=True)"


def make_stratified_split(labels: Sequence[int], val_frac: float = 0.1, seed: int = 0) -> tuple[list[int], list[int]]:
    """Kembalikan indeks latih dan indeks validasi internal, masing-masing terurut naik."""
    from sklearn.model_selection import train_test_split

    indices = list(range(len(labels)))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_frac, stratify=list(labels), random_state=seed, shuffle=True
    )
    return sorted(train_idx), sorted(val_idx)


def relative_path(path: str, data_root: str | os.PathLike) -> str:
    """Path relatif terhadap folder data dengan pemisah '/', misalnya train/n01440764/x.JPEG."""
    return Path(os.path.relpath(path, data_root)).as_posix()


def sha256_lines(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def build_split_record(dataset, data_root, train_idx, val_idx, seed: int, val_frac: float) -> dict:
    """Susun isi split_seed0.json dari ImageFolder(train/) dan indeks hasil pemisahan."""
    import sklearn

    files = [relative_path(p, data_root) for p, _ in dataset.samples]
    labels = [y for _, y in dataset.samples]
    train_files = [files[i] for i in train_idx]
    val_files = [files[i] for i in val_idx]
    per_class = {}
    for cls, k in dataset.class_to_idx.items():
        per_class[cls] = {
            "total": sum(1 for y in labels if y == k),
            "train": sum(1 for i in train_idx if labels[i] == k),
            "val": sum(1 for i in val_idx if labels[i] == k),
        }
    return {
        "version": SPLIT_VERSION,
        "seed": seed,
        "val_frac": val_frac,
        "method": METHOD,
        "sklearn_version": sklearn.__version__,
        "n_total": len(files),
        "n_train": len(train_files),
        "n_val": len(val_files),
        "classes": list(dataset.classes),
        "class_to_idx": dict(dataset.class_to_idx),
        "per_class": per_class,
        "sha256_train_files": sha256_lines(train_files),
        "sha256_val_files": sha256_lines(val_files),
        "train_files": train_files,
        "val_files": val_files,
    }


def save_split(path, dataset, data_root, train_idx, val_idx, seed: int = 0, val_frac: float = 0.1) -> dict:
    record = build_split_record(dataset, data_root, train_idx, val_idx, seed, val_frac)
    write_json(path, record)
    return record


def load_split(path) -> dict:
    return read_json(path)


def resolve_indices(split: dict, dataset, data_root) -> tuple[list[int], list[int]]:
    """Ubah daftar path di berkas split menjadi indeks pada ImageFolder(train/) yang diberikan."""
    index_of = {relative_path(p, data_root): i for i, (p, _) in enumerate(dataset.samples)}
    missing = [f for f in split["train_files"] + split["val_files"] if f not in index_of]
    if missing:
        raise ValueError(f"{len(missing)} path di berkas split tidak ada di dataset, contoh: {missing[:3]}")
    return [index_of[f] for f in split["train_files"]], [index_of[f] for f in split["val_files"]]


def verify_split(split: dict, dataset, data_root,
                 expected_train: int = EXPECTED_N_TRAIN, expected_val: int = EXPECTED_N_VAL) -> list[dict]:
    """Cek kriteria Tahap 1 untuk berkas split terhadap ImageFolder(train/)."""
    checks: list[dict] = []

    def add(name, expected, actual):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": expected == actual})

    train_files, val_files = split["train_files"], split["val_files"]
    all_files = {relative_path(p, data_root) for p, _ in dataset.samples}
    add("jumlah latih", expected_train, len(train_files))
    add("jumlah validasi internal", expected_val, len(val_files))
    add("tidak ada duplikat di dalam split", True,
        len(set(train_files)) == len(train_files) and len(set(val_files)) == len(val_files))
    add("irisan latih dan validasi kosong", 0, len(set(train_files) & set(val_files)))
    add("gabungan sama dengan semua berkas train/", True, set(train_files) | set(val_files) == all_files)
    add("tidak ada path dari val/", 0, sum(1 for f in train_files + val_files if not f.startswith("train/")))
    add("class_to_idx sama dengan dataset", True, split["class_to_idx"] == dataset.class_to_idx)
    add("sha256 daftar latih cocok", split["sha256_train_files"], sha256_lines(train_files))
    add("sha256 daftar validasi cocok", split["sha256_val_files"], sha256_lines(val_files))

    frac = split["val_frac"]
    worst = max(abs(v["val"] - frac * v["total"]) for v in split["per_class"].values())
    checks.append({"name": "stratifikasi: selisih validasi per kelas paling banyak 1 gambar dari 10%",
                   "expected": "<= 1", "actual": round(worst, 3), "ok": worst <= 1})
    return checks
