"""Simpan dan muat checkpoint secara atomik (RENCANA_IMPLEMENTASI 4.4, TRN-09, R2, R4).

Isi state: model, optimizer (termasuk buffer momentum), scheduler, epoch terakhir yang selesai,
rng (python, numpy, torch, cuda), config, config_sha256, n_resume.
Berkas ditulis ke <nama>.tmp lalu diganti nama, sehingga checkpoint lama tetap utuh bila sesi putus saat menulis.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

REQUIRED_KEYS = ("model", "optimizer", "scheduler", "epoch", "rng", "config", "config_sha256")


def save_checkpoint(path: str | os.PathLike, state: dict) -> int:
    """Tulis checkpoint dan kembalikan ukurannya dalam byte."""
    missing = [k for k in REQUIRED_KEYS if k not in state]
    if missing:
        raise KeyError(f"state checkpoint tidak lengkap: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path.stat().st_size


def load_checkpoint(path: str | os.PathLike, map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=True)
    missing = [k for k in REQUIRED_KEYS if k not in state]
    if missing:
        raise KeyError(f"checkpoint {path} tidak lengkap: {missing}")
    return state
