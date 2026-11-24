"""Pengukuran waktu dan memori (RENCANA_IMPLEMENTASI 4.5, Tahap 4, N-10, KOM-01 sampai KOM-04).

Inferensi (N-10): model.eval(), torch.no_grad(), input 1x3x128x128 sudah di perangkat, 20 iterasi pemanasan,
200 iterasi terukur, setiap iterasi diakhiri sinkronisasi. Hasilnya rata-rata dan median ms per gambar.

Langkah latih: input acak dengan seed tetap sudah di perangkat, sehingga yang terukur hanya komputasi model,
sama dengan rumus Laporan [L 6.6]. Langkah memakai train_step dari rxnet.train (SGD, momentum 0,9, wd 5e-4).
Memori dipisah menjadi tiga angka supaya bisa dibandingkan dengan KOM-02:
- peak_first_gb: puncak selama langkah pertama (termasuk percobaan algoritme cudnn.benchmark),
- peak_steady_gb: puncak selama langkah terukur sesudah pemanasan,
- activation_gb: selisih memori teralokasi sesudah dan sebelum forward (tensor yang disimpan untuk backward),
- static_gb: memori teralokasi sesudah satu langkah lengkap (bobot, gradien, momentum, dan batch input).
Semua angka GB memakai pembagi 10^9 (desimal, sama dengan Lampiran A.3).
"""

from __future__ import annotations

import statistics
import time

import torch
from torch import nn

from rxnet.train.engine import sync, train_step
from rxnet.train.optim import build_optimizer

GB = 1e9


def _stats_ms(times_s: list[float], per: int) -> dict:
    ms = [t * 1000.0 / per for t in times_s]
    return {"mean": statistics.mean(ms), "median": statistics.median(ms), "min": min(ms), "max": max(ms)}


@torch.no_grad()
def measure_inference(model: nn.Module, device, n_warmup: int = 20, n_iter: int = 200,
                      input_shape: tuple = (1, 3, 128, 128)) -> dict:
    device = torch.device(device)
    model.eval()
    x = torch.randn(*input_shape, generator=torch.Generator().manual_seed(0)).to(device)
    for _ in range(n_warmup):
        model(x)
    sync(device)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        model(x)
        sync(device)
        times.append(time.perf_counter() - t0)
    st = _stats_ms(times, input_shape[0])
    return {"batch_size": input_shape[0], "input_shape": list(input_shape), "n_warmup": n_warmup, "n_iter": n_iter,
            "ms_per_image_mean": st["mean"], "ms_per_image_median": st["median"],
            "ms_per_image_min": st["min"], "ms_per_image_max": st["max"]}


def measure_train_step(model: nn.Module, batch_size: int, device, n_warmup: int = 5, n_iter: int = 30,
                       lr: float = 0.01, img_size: int = 128, num_classes: int = 10) -> dict:
    """Waktu satu langkah latih dan memori puncak. Hasil: s_per_batch, peak_mem_gb (= peak_steady_gb), dan rinciannya."""
    if n_warmup < 2:
        raise ValueError("n_warmup minimal 2: langkah pertama dan satu langkah pengukur aktivasi")
    device = torch.device(device)
    cuda = device.type == "cuda"
    model.to(device).train()
    opt = build_optimizer(model, lr)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(batch_size, 3, img_size, img_size, generator=g).to(device)
    y = torch.randint(0, num_classes, (batch_size,), generator=g).to(device)
    losses: list[float] = []

    def mem() -> float | None:
        return torch.cuda.memory_allocated(device) / GB if cuda else None

    sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses.append(train_step(model, x, y, opt)[0])
    sync(device)
    t_first = time.perf_counter() - t0
    peak_first = torch.cuda.max_memory_allocated(device) / GB if cuda else None

    # Satu langkah pemanasan dipakai untuk mengukur memori aktivasi (langkahnya sama dengan train_step).
    opt.zero_grad(set_to_none=True)
    sync(device)
    before = mem()
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, y)
    sync(device)
    after_fwd = mem()
    loss.backward()
    opt.step()
    losses.append(loss.item())
    del logits, loss
    sync(device)
    static = mem()

    for _ in range(n_warmup - 2):
        losses.append(train_step(model, x, y, opt)[0])
    sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        losses.append(train_step(model, x, y, opt)[0])
        sync(device)
        times.append(time.perf_counter() - t0)
    peak_steady = torch.cuda.max_memory_allocated(device) / GB if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) / GB if cuda else None
    activation = None if before is None else after_fwd - before
    nonfinite = sum(1 for v in losses if not torch.isfinite(torch.tensor(v)))
    return {
        "batch_size": batch_size, "img_size": img_size, "lr": lr, "n_warmup": n_warmup, "n_iter": n_iter,
        "s_per_batch": statistics.mean(times), "s_per_batch_median": statistics.median(times),
        "s_per_batch_min": min(times), "s_per_batch_max": max(times), "s_first_step": t_first,
        "peak_mem_gb": peak_steady, "peak_steady_gb": peak_steady, "peak_first_gb": peak_first,
        "peak_reserved_gb": reserved, "activation_gb": activation,
        "activation_elements_per_image": None if activation is None else activation * GB / 4 / batch_size,
        "static_gb": static, "nonfinite_steps": nonfinite,
    }
