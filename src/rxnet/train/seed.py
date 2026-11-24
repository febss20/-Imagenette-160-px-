"""Seed dan state RNG (RENCANA_IMPLEMENTASI 4.4, TRN-07, TEMUAN-06).

State RNG disimpan dalam bentuk yang lolos torch.load(weights_only=True): array numpy diubah ke tensor.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from rxnet.data.loaders import epoch_seed


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # juga menyeed semua perangkat CUDA


def epoch_generator(seed: int, epoch: int) -> torch.Generator:
    """Generator untuk urutan batch dan seed augmentasi satu epoch (sama dengan rxnet.data.set_loader_epoch)."""
    g = torch.Generator()
    g.manual_seed(epoch_seed(seed, epoch))
    return g


def get_rng_state() -> dict:
    name, keys, pos, has_gauss, gauss = np.random.get_state(legacy=True)
    state = {
        "python": random.getstate(),
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), int(pos), int(has_gauss), float(gauss)),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(_to_tuple(state["python"]))
    name, keys, pos, has_gauss, gauss = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, gauss))
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _to_tuple(obj):
    """random.setstate menuntut tuple bersarang, sedangkan pemuatan bisa mengembalikan list."""
    if isinstance(obj, (list, tuple)):
        return tuple(_to_tuple(o) for o in obj)
    return obj
