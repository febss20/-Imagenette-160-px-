"""Satu epoch latih dan evaluasi satu loader (RENCANA_IMPLEMENTASI 4.4, TRN-05, TRN-06, N-15, N-16).

- Loss cross entropy. Loss dan akurasi latih dirata-rata per gambar atas batch selama epoch (N-16).
- Model dalam mode train saat latih dan mode eval saat validasi (N-15).
- Bila loss tidak berhingga, epoch dihentikan dan ditandai divergen (R6).
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

_criterion = nn.CrossEntropyLoss()


def sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def train_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               optimizer: torch.optim.Optimizer) -> tuple[float, int]:
    """Satu langkah SGD. Mengembalikan (loss batch, jumlah prediksi benar). Tidak melangkah bila loss tidak berhingga."""
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = _criterion(logits, y)
    loss_value = loss.item()
    if not math.isfinite(loss_value):
        return loss_value, 0
    loss.backward()
    optimizer.step()
    correct = (logits.detach().argmax(1) == y).sum().item()
    return loss_value, correct


def train_one_epoch(model: nn.Module, loader, optimizer: torch.optim.Optimizer, device,
                    max_steps: int | None = None) -> dict:
    model.train()
    sync(device)
    t0 = time.perf_counter()
    loss_sum, correct, n, steps, diverged = 0.0, 0, 0, 0, False
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss_value, c = train_step(model, x, y, optimizer)
        if not math.isfinite(loss_value):
            diverged = True
            break
        bs = y.numel()
        loss_sum += loss_value * bs
        correct += c
        n += bs
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    sync(device)
    return {
        "loss": loss_sum / n if n else float("nan"),
        "acc": correct / n if n else float("nan"),
        "steps": steps,
        "time_s": time.perf_counter() - t0,
        "diverged": diverged,
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device) -> dict:
    model.eval()
    sync(device)
    t0 = time.perf_counter()
    loss_sum, n = 0.0, 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        n += y.numel()
        y_true += y.tolist()
        y_pred += logits.argmax(1).tolist()
    sync(device)
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    return {
        "loss": loss_sum / n if n else float("nan"),
        "acc": correct / n if n else float("nan"),
        "y_true": y_true,
        "y_pred": y_pred,
        "time_s": time.perf_counter() - t0,
    }
