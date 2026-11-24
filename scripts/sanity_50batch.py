"""Uji 50 batch, laju loader, dan checkpoint (RENCANA_IMPLEMENTASI Tahap 3, KOM-02, KOM-04, TRN-09, R4).

Langkah:
1. Laju pemuatan data: iterasi loader latih epoch 1 tanpa model.
2. 50 langkah SGD pada loader latih asli (B = 64, lr 0,05, seed 0, epoch 1, mode train, FP32).
   Tidak boleh ada NaN atau Inf. Rata-rata loss 10 langkah terakhir harus lebih kecil daripada 10 langkah pertama.
   Detik per batch (tanpa 5 langkah pertama) dan memori puncak dicatat lalu dibandingkan dengan 0,33 detik dan 3,8 GB.
3. Checkpoint lengkap disimpan atomik ke --ckpt-dir (Drive), ukurannya dicatat, lalu dimuat ulang dan dicek.

Mode --full-epoch (Tahap 4, N-11, R1, R7, R12): satu epoch penuh plus validasi internal untuk setiap pasangan
arsitektur dan batch di --epoch-configs, memakai train_one_epoch dan evaluate_loader yang sama dengan runner.
t_epoch_s = t_train_s + t_val_s dibandingkan dengan 45 detik (0,75 menit) untuk ResNeXt-50 dan 26,4 detik
(0,44 menit) untuk ResNeXt-26. Waktu simpan checkpoint ke Drive dicatat terpisah.

Pemakaian (Colab):
    python scripts/sanity_50batch.py --data-root /content/data/imagenette2-160 \
        --ckpt-dir /content/drive/MyDrive/imagenette_rx/runs/_sanity --out .../results/sanity_50batch_colab.json
    python scripts/sanity_50batch.py --full-epoch --data-root /content/data/imagenette2-160 \
        --ckpt-dir /content/drive/MyDrive/imagenette_rx/runs/_sanity --out .../results/sanity_full_epoch_colab.json
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import torch

from rxnet.common.io import write_json
from rxnet.data import build_loaders, default_num_workers, set_loader_epoch
from rxnet.evaluation.complexity import count_params
from rxnet.model import build_model
from rxnet.train import (
    build_optimizer,
    build_scheduler,
    evaluate_loader,
    get_rng_state,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    train_step,
)
from rxnet.train.engine import sync

# Laporan Tabel 6.7 dan Subbab 6.6.
REPORT_S_PER_BATCH = 0.33
REPORT_MEM_GB = 3.8
REPORT_CKPT_MB = 184.0
# 0,75 menit per epoch untuk ResNeXt-50 di semua batch (KOM-04, KOM-05) dan 0,44 menit untuk ResNeXt-26.
REPORT_EPOCH_S = {"resnext50_32x4d": 45.0, "resnext26_32x4d": 26.4}
DEFAULT_EPOCH_CONFIGS = "resnext50_32x4d:64,resnext50_32x4d:32,resnext26_32x4d:64,resnext50_32x4d:128"


def ckpt_tensor_bytes_estimate(model: torch.nn.Module) -> int:
    """Bobot dan momentum FP32 ditambah buffer BN (running_mean, running_var FP32, num_batches_tracked int64).

    Untuk ResNeXt-50: 2 x 23.000.394 x 4 + 2 x 34.112 x 4 + 53 x 8 = 184.276.472 byte (Lampiran A.3) [hitungan].
    """
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    return 2 * count_params(model) * 4 + 2 * sum(b.num_features for b in bns) * 4 + len(bns) * 8


def measure_loader(loader, n_batches: int, skip: int) -> dict:
    times = []
    t = time.perf_counter()
    for i, (x, _) in enumerate(loader):
        now = time.perf_counter()
        times.append(now - t)
        t = now
        if i + 1 >= n_batches:
            break
    steady = times[skip:]
    bs = loader.batch_size
    return {"n_batches": len(times), "first_batch_s": times[0],
            "mean_s_per_batch": statistics.mean(steady), "images_per_s": bs / statistics.mean(steady)}


def full_epoch(data_root, split_file, arch: str, batch_size: int, device: torch.device, num_workers: int,
               ckpt_dir, lr: float = 0.01, keep_ckpt: bool = False, loader_kwargs: dict | None = None) -> dict:
    """Satu epoch latih penuh (epoch 1, seed 0) dan validasi internal, dengan waktu dan memori puncak."""
    loaders = build_loaders(data_root, split_file, batch_size, seed=0, num_workers=num_workers,
                            **(loader_kwargs or {}))
    train_loader, val_loader = loaders["train"], loaders["val_internal"]
    set_loader_epoch(train_loader, 0, 1)
    t0 = time.perf_counter()
    it = iter(train_loader)
    next(it)
    first_batch_s = time.perf_counter() - t0
    del it

    set_seed(0)
    model = build_model(arch, 10).to(device)
    opt = build_optimizer(model, lr)
    sched = build_scheduler(opt, 30)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    set_loader_epoch(train_loader, 0, 1)
    tr = train_one_epoch(model, train_loader, opt, device)
    va = evaluate_loader(model, val_loader, device)
    sched.step()
    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None

    ckpt_path = Path(ckpt_dir) / f"ckpt_epoch_{arch}_b{batch_size}.pt"
    t0 = time.perf_counter()
    size = save_checkpoint(ckpt_path, {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                       "scheduler": sched.state_dict(), "epoch": 1, "rng": get_rng_state(),
                                       "config": {"run_id": "sanity_full_epoch", "arch": arch, "lr": lr,
                                                  "batch_size": batch_size},
                                       "config_sha256": "sanity", "n_resume": 0})
    t_ckpt = time.perf_counter() - t0
    if not keep_ckpt:
        ckpt_path.unlink()
    del model, opt, sched
    t_epoch = tr["time_s"] + va["time_s"]
    report_s = REPORT_EPOCH_S.get(arch)
    return {
        "arch": arch, "batch_size": batch_size, "lr": lr, "num_workers": num_workers, "oom": False,
        "n_train": len(train_loader.dataset), "n_val": len(val_loader.dataset),
        "expected_steps": len(train_loader), "train_steps": tr["steps"], "val_batches": len(val_loader),
        "diverged": tr["diverged"], "train_loss": tr["loss"], "train_acc": tr["acc"],
        "val_loss": va["loss"], "val_acc": va["acc"],
        "loader_first_batch_s": first_batch_s,
        "t_train_s": tr["time_s"], "t_val_s": va["time_s"], "t_epoch_s": t_epoch,
        "s_per_step": tr["time_s"] / tr["steps"] if tr["steps"] else None,
        "t_ckpt_save_s": t_ckpt, "ckpt_size_bytes": size,
        "minutes_per_epoch_with_ckpt": (t_epoch + t_ckpt) / 60,
        "report_t_epoch_s": report_s, "t_epoch_ratio_to_report": t_epoch / report_s if report_s else None,
        "peak_mem_epoch_gb": mem_gb,
    }


def main_full_epoch(a, device: torch.device, nw: int) -> int:
    checks: list[dict] = []
    epochs = []
    for item in a.epoch_configs.split(","):
        arch, b = item.strip().split(":")
        b = int(b)
        try:
            e = full_epoch(a.data_root, a.split_file, arch, b, device, nw, a.ckpt_dir, a.epoch_lr, a.keep_ckpt)
        except torch.cuda.OutOfMemoryError as err:
            e = {"arch": arch, "batch_size": b, "oom": True, "error": str(err).splitlines()[0]}
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        epochs.append(e)
        base = arch == "resnext50_32x4d" and b == 64
        name = f"{arch} B = {b}"
        if e["oom"]:
            checks.append({"name": f"{name}: epoch penuh tanpa OOM", "expected": "tanpa OOM", "actual": "OOM",
                           "ok": False, "blocking": base})
            print(f"{name}: OOM")
            continue
        ok_steps = e["train_steps"] == e["expected_steps"] and not e["diverged"]
        checks.append({"name": f"{name}: langkah latih penuh tanpa divergen", "expected": e["expected_steps"],
                       "actual": e["train_steps"], "ok": ok_steps, "blocking": True})
        checks.append({"name": f"{name}: t_epoch_s", "expected": f"Laporan {e['report_t_epoch_s']}",
                       "actual": round(e["t_epoch_s"], 2), "ok": True, "blocking": False})
        print(f"{name}: latih {e['t_train_s']:.1f} detik ({e['train_steps']} langkah, {e['s_per_step']:.4f} "
              f"detik per langkah), validasi {e['t_val_s']:.1f} detik, epoch {e['t_epoch_s']:.1f} detik, "
              f"checkpoint {e['t_ckpt_save_s']:.1f} detik")
    report = {
        "ok": all(c["ok"] for c in checks if c["blocking"]),
        "mode": "full_epoch",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "num_workers": nw,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if device.type == "cuda" else None,
        "epochs": epochs,
        "checks": checks,
    }
    for c in checks:
        status = "LULUS" if c["ok"] and c["blocking"] else ("CATAT" if not c["blocking"] else "GAGAL")
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Uji 50 batch")
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-file", default="splits/split_seed0.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--arch", default="resnext50_32x4d")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--skip", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--keep-ckpt", action="store_true")
    p.add_argument("--full-epoch", action="store_true", help="mode Tahap 4: satu epoch penuh per konfigurasi")
    p.add_argument("--epoch-configs", default=DEFAULT_EPOCH_CONFIGS)
    p.add_argument("--epoch-lr", type=float, default=0.01)
    p.add_argument("--out")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    nw = default_num_workers() if a.num_workers is None else a.num_workers
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True       # N-12
        torch.backends.cudnn.deterministic = False
    if a.full_epoch:
        return main_full_epoch(a, device, nw)

    checks: list[dict] = []

    def add(name, expected, actual, ok, blocking=True):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": bool(ok), "blocking": blocking})

    loaders = build_loaders(a.data_root, a.split_file, a.batch_size, seed=0, num_workers=nw)
    train_loader = loaders["train"]

    set_loader_epoch(train_loader, 0, 1)
    loader_rate = measure_loader(train_loader, a.steps, a.skip)
    print(f"loader saja: {loader_rate['mean_s_per_batch']:.3f} detik per batch, "
          f"{loader_rate['images_per_s']:.0f} gambar per detik, num_workers {nw}")

    set_seed(0)
    model = build_model(a.arch, 10).to(device)
    model.train()
    opt = build_optimizer(model, a.lr)
    sched = build_scheduler(opt, 30)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    set_loader_epoch(train_loader, 0, 1)
    losses, t_compute, t_wall = [], [], []
    t_prev = time.perf_counter()
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        sync(device)
        t0 = time.perf_counter()
        loss, _ = train_step(model, x, y, opt)
        sync(device)
        t1 = time.perf_counter()
        losses.append(loss)
        t_compute.append(t1 - t0)
        t_wall.append(t1 - t_prev)
        t_prev = t1
        if i + 1 >= a.steps:
            break
    finite = all(torch.isfinite(torch.tensor(losses)).tolist())
    first10, last10 = statistics.mean(losses[:10]), statistics.mean(losses[-10:])
    s_compute = statistics.mean(t_compute[a.skip:])
    s_wall = statistics.mean(t_wall[a.skip:])
    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    reserved_gb = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else None

    add("jumlah langkah", a.steps, len(losses), len(losses) == a.steps)
    add("tidak ada NaN atau Inf", True, finite, finite)
    add("rata-rata loss 10 terakhir < 10 pertama", f"< {first10:.4f}", round(last10, 4), last10 < first10)
    add("detik per batch komputasi (tanpa 5 langkah pertama)", f"Laporan {REPORT_S_PER_BATCH}", round(s_compute, 4),
        True, blocking=False)
    add("detik per batch termasuk tunggu data", f"Laporan {REPORT_S_PER_BATCH}", round(s_wall, 4), True,
        blocking=False)
    add("memori puncak teralokasi (GB)", f"Laporan {REPORT_MEM_GB}", None if mem_gb is None else round(mem_gb, 3),
        True, blocking=False)

    ckpt_dir = Path(a.ckpt_dir)
    ckpt_path = ckpt_dir / "ckpt_sanity.pt"
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
             "epoch": 0, "rng": get_rng_state(),
             "config": {"run_id": "sanity_50batch", "arch": a.arch, "lr": a.lr, "batch_size": a.batch_size},
             "config_sha256": "sanity", "n_resume": 0}
    t0 = time.perf_counter()
    size = save_checkpoint(ckpt_path, state)
    t_save = time.perf_counter() - t0
    t0 = time.perf_counter()
    loaded = load_checkpoint(ckpt_path, map_location="cpu")
    t_load = time.perf_counter() - t0
    estimate = ckpt_tensor_bytes_estimate(model)
    n_mom = sum("momentum_buffer" in v for v in loaded["optimizer"]["state"].values())
    same_weights = all(torch.equal(loaded["model"][k], v.cpu()) for k, v in model.state_dict().items())

    add("checkpoint tersimpan tanpa berkas .tmp tersisa", True,
        ckpt_path.exists() and not ckpt_path.with_name(ckpt_path.name + ".tmp").exists(),
        ckpt_path.exists() and not ckpt_path.with_name(ckpt_path.name + ".tmp").exists())
    add("buffer momentum termuat untuk semua parameter", sum(1 for _ in model.parameters()), n_mom,
        n_mom == sum(1 for _ in model.parameters()))
    add("bobot termuat identik", True, same_weights, same_weights)
    add("ukuran checkpoint (byte)", f"perkiraan tensor {estimate}", size, True, blocking=False)
    if not a.keep_ckpt:
        ckpt_path.unlink()

    report = {
        "ok": all(c["ok"] for c in checks if c["blocking"]),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "arch": a.arch, "batch_size": a.batch_size, "lr": a.lr, "num_workers": nw,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if device.type == "cuda" else None,
        "loader_only": loader_rate,
        "losses": losses,
        "loss_first10_mean": first10, "loss_last10_mean": last10,
        "s_per_batch_compute": s_compute, "s_per_batch_wall": s_wall,
        "s_per_batch_compute_ratio_to_report": s_compute / REPORT_S_PER_BATCH,
        "peak_mem_allocated_gb": mem_gb, "peak_mem_reserved_gb": reserved_gb,
        "peak_mem_ratio_to_report": None if mem_gb is None else mem_gb / REPORT_MEM_GB,
        "checkpoint": {"path": str(ckpt_path), "size_bytes": size, "size_mb": size / 1e6,
                       "tensor_bytes_estimate": estimate, "report_mb": REPORT_CKPT_MB,
                       "overhead_bytes": size - estimate, "save_s": t_save, "load_s": t_load,
                       "kept": a.keep_ckpt},
        "checks": checks,
    }
    for c in checks:
        status = "LULUS" if c["ok"] and c["blocking"] else ("CATAT" if not c["blocking"] else "GAGAL")
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    print(f"checkpoint {size / 1e6:.1f} MB, simpan {t_save:.1f} detik, muat {t_load:.1f} detik")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
