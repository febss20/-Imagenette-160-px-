"""Inisialisasi bobot (RENCANA_IMPLEMENTASI MOD-07 dan N-02).

- Konvolusi: Kaiming normal, mode fan_out, nonlinearity relu.
- BN: gamma = 1, beta = 0. Tidak ada inisialisasi gamma nol pada BN terakhir blok.
- FC: bawaan PyTorch (tidak diubah).
"""

from __future__ import annotations

from torch import nn


def init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
