"""Optimizer dan penjadwal (RENCANA_IMPLEMENTASI 4.4, TRN-01, TRN-03, N-05, TEMUAN-09).

SGD dengan weight decay untuk semua parameter, termasuk BN dan bias FC (satu grup parameter).
Cosine annealing dengan T_max = jumlah epoch run dan step() sekali di akhir setiap epoch.
"""

from __future__ import annotations

import math

import torch
from torch import nn

MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4


def build_optimizer(model: nn.Module, lr: float, momentum: float = MOMENTUM,
                    weight_decay: float = WEIGHT_DECAY, nesterov: bool = False) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                           weight_decay=weight_decay, nesterov=nesterov)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int,
                    eta_min: float = 0.0) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)


def lr_at_epoch(lr0: float, epoch: int, epochs: int, eta_min: float = 0.0) -> float:
    """Learning rate selama epoch ke-epoch (mulai dari 1): eta_min + (lr0 - eta_min)(1 + cos(pi(e - 1)/E)) / 2."""
    if not 1 <= epoch <= epochs:
        raise ValueError(f"epoch {epoch} di luar 1..{epochs}")
    return eta_min + (lr0 - eta_min) * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2
