"""Memuat implementasi modul dari dotted path (RENCANA_IMPLEMENTASI 4.8.2, kunci "impl").

Contoh: {"model": "rxnet.model"} untuk acuan, {"model": "members.anggota1.adapter"} untuk anggota.
"""

from __future__ import annotations

import importlib
from types import ModuleType

DEFAULT_IMPL = {"data": "rxnet.data", "model": "rxnet.model", "train": "rxnet.train",
                "evaluation": "rxnet.evaluation"}


def load_impl(dotted: str) -> ModuleType:
    return importlib.import_module(dotted)


def resolve_impl(impl: dict | None) -> dict[str, ModuleType]:
    merged = {**DEFAULT_IMPL, **(impl or {})}
    return {k: load_impl(v) for k, v in merged.items()}
