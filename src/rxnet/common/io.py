"""Baca tulis berkas hasil (RENCANA_IMPLEMENTASI Bagian 4.8)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def write_json(path: str | os.PathLike, obj: Any) -> None:
    """Tulis JSON secara atomik: tulis ke berkas sementara lalu ganti nama."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | os.PathLike, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def read_csv_rows(path: str | os.PathLike) -> list[dict[str, str]]:
    """Baca CSV berkepala sebagai daftar dict. Berkas yang belum ada memberi daftar kosong."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: str | os.PathLike, fieldnames: list[str], rows: list[dict]) -> None:
    """Tulis ulang seluruh CSV secara atomik (dipakai saat resume membuang baris sisa)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def append_csv_row(path: str | os.PathLike, fieldnames: list[str], row: dict) -> None:
    """Tambah satu baris. Kepala ditulis bila berkas belum ada. Ditulis ulang atomik supaya tidak setengah jadi."""
    rows = read_csv_rows(path)
    rows.append(row)
    write_csv_rows(path, fieldnames, rows)


def canonical_json_sha256(obj: Any) -> str:
    """sha256 dari JSON kanonik (kunci terurut, tanpa spasi)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
