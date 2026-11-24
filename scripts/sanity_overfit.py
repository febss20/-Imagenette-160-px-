"""Uji overfit satu batch (RENCANA_IMPLEMENTASI Tahap 3, N-18).

Batch tetap 64 gambar (fixed_batch.pt, transformasi eval), mode train, SGD lr 0,01, momentum 0,9,
wd 5e-4, tanpa penjadwal. KEPUTUSAN kriteria: akurasi batch 100% dan loss di bawah 0,05 sebelum langkah ke-300.
Akurasi dan loss diukur dari forward setiap langkah, yaitu sebelum pembaruan langkah itu. Jadi bila kriteria
pertama kali terpenuhi pada forward ke-k, model sudah menjalani k - 1 pembaruan, dan syaratnya k - 1 < 300.

Pemakaian (Colab):
    python scripts/sanity_overfit.py --fixture .../fixtures/fixed_batch.pt --data-root /content/data/imagenette2-160 \
        --device cuda --out .../results/sanity_overfit_colab.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from rxnet.common.io import read_json, write_json
from rxnet.data import fixed_batch
from rxnet.model import build_model
from rxnet.train import build_optimizer, set_seed, train_step
from rxnet.train.engine import sync

MAX_UPDATES = 300
LOSS_TARGET = 0.05
LR = 0.01


def tensor_sha256(t: torch.Tensor) -> str:
    import hashlib
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(batch: dict, device: str, arch: str, lr: float, max_updates: int, loss_target: float) -> dict:
    set_seed(0)
    model = build_model(arch, 10).to(device)
    model.train()
    opt = build_optimizer(model, lr)
    x, y = batch["x"].to(device), batch["y"].to(device)
    n = y.numel()
    losses, accs, success_forward = [], [], None
    sync(device)
    t0 = time.perf_counter()
    for k in range(1, max_updates + 2):  # forward ke-(max_updates + 1) melihat model setelah max_updates pembaruan
        loss, correct = train_step(model, x, y, opt)
        losses.append(loss)
        accs.append(correct / n)
        if not math.isfinite(loss):
            break
        if correct == n and loss < loss_target:
            success_forward = k
            break
    sync(device)
    updates = None if success_forward is None else success_forward - 1
    return {
        "initial_loss": losses[0],
        "ln10": math.log(10),
        "success_forward": success_forward,
        "updates_before_success": updates,
        "final_loss": losses[-1],
        "final_acc": accs[-1],
        "losses": losses,
        "accs": accs,
        "seconds": time.perf_counter() - t0,
        "ok_finite": all(math.isfinite(v) for v in losses),
        "ok_success": updates is not None and updates < max_updates,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Uji overfit satu batch")
    p.add_argument("--fixture", help="fixed_batch.pt dari make_fixtures.py")
    p.add_argument("--data-root", help="bila diisi, batch juga dibuat dari data lalu dibandingkan dengan fixture")
    p.add_argument("--split-file", default="splits/split_seed0.json")
    p.add_argument("--manifest", default="bench/fixtures/MANIFEST.json")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--arch", default="resnext50_32x4d")
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--max-updates", type=int, default=MAX_UPDATES)
    p.add_argument("--loss-target", type=float, default=LOSS_TARGET)
    p.add_argument("--out")
    a = p.parse_args(argv)
    if not a.fixture and not a.data_root:
        p.error("isi --fixture atau --data-root")

    checks: list[dict] = []
    built = fixed_batch(Path(a.data_root), Path(a.split_file), a.n) if a.data_root else None
    batch = torch.load(a.fixture, weights_only=True) if a.fixture else built
    if a.fixture and built is not None:
        diff = (batch["x"] - built["x"]).abs().max().item()
        checks.append({"name": "batch dari data sama dengan fixture (selisih maksimum)", "expected": 0.0,
                       "actual": diff, "ok": diff == 0.0 and batch["files"] == built["files"], "blocking": False})
    if Path(a.manifest).exists() and a.n == 64:
        expected = read_json(a.manifest)["info"].get("fixed_batch_x_sha256")
        actual = tensor_sha256(batch["x"])
        checks.append({"name": "isi tensor batch sama dengan MANIFEST laptop", "expected": expected,
                       "actual": actual, "ok": expected == actual, "blocking": False})

    res = run(batch, a.device, a.arch, a.lr, a.max_updates, a.loss_target)
    checks.append({"name": "loss awal berhingga", "expected": "berhingga", "actual": res["initial_loss"],
                   "ok": math.isfinite(res["initial_loss"]), "blocking": True})
    checks.append({"name": "tidak ada NaN atau Inf", "expected": True, "actual": res["ok_finite"],
                   "ok": res["ok_finite"], "blocking": True})
    checks.append({"name": f"akurasi 100% dan loss < {a.loss_target} sebelum {a.max_updates} pembaruan",
                   "expected": f"< {a.max_updates}", "actual": res["updates_before_success"],
                   "ok": res["ok_success"], "blocking": True})

    report = {
        "ok": all(c["ok"] for c in checks if c["blocking"]),
        "device": a.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and a.device.startswith("cuda") else None,
        "torch": torch.__version__,
        "arch": a.arch, "lr": a.lr, "n": int(batch["y"].numel()),
        "labels": batch["y"].tolist(),
        "result": res,
        "checks": checks,
    }
    for c in checks:
        status = "LULUS" if c["ok"] else ("GAGAL" if c["blocking"] else "CATAT")
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    print(f"loss awal {res['initial_loss']:.4f} (ln 10 = {math.log(10):.4f}), "
          f"loss akhir {res['final_loss']:.4f}, akurasi akhir {res['final_acc']:.3f}, {res['seconds']:.1f} detik")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
