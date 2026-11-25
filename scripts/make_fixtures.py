"""Bekukan fixture pembanding di CPU (RENCANA_IMPLEMENTASI 4.7, Tahap 3).

Pemakaian:
    python scripts/make_fixtures.py --data-root data/imagenette2-160            # buat semua fixture Tahap 3
    python scripts/make_fixtures.py --check --dir /content/drive/MyDrive/imagenette_rx/fixtures

    python scripts/make_fixtures.py --from-eval results/runs/r01/eval_val.json      # Tahap 6

Berkas .pt tidak masuk git (Subbab 1.3). Yang masuk git: MANIFEST.json dan fixture JSON.
preds_ref.json dan metrics_ref.json dibuat di Tahap 6 dari eval_val.json model akhir seed 0, karena butuh hasil run.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import platform
import shutil
import sys
import time
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from rxnet.common.env import package_versions
from rxnet.common.io import read_json, sha256_file, write_json
from rxnet.data import build_eval_transform, fixed_batch
from rxnet.evaluation.complexity import complexity_report, count_macs, count_params
from rxnet.evaluation.metrics import compute_metrics
from rxnet.model import resnext26_32x4d, resnext50_32x4d
from rxnet.train import build_optimizer, build_scheduler, set_seed, train_step

SGD_LR = 0.05  # 4.7: sgd_step_ref.pt memakai lr 0,05
N_EVAL_TENSORS = 32
N_FIXED_BATCH = 64
SCHEDULE_EPOCHS = (15, 30, 50)
SCHEDULE_LRS = (0.01, 0.05, 0.1)
PENDING = {"preds_ref.json": "Tahap 6", "metrics_ref.json": "Tahap 6"}


def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 isi tensor (byte mentah, urutan C). Dipakai untuk membandingkan isi antarmesin tanpa memindah berkas."""
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def lr_schedule_ref() -> dict:
    out = {}
    for epochs in SCHEDULE_EPOCHS:
        out[str(epochs)] = {}
        for lr0 in SCHEDULE_LRS:
            opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr0, momentum=0.9)
            sched = build_scheduler(opt, epochs)
            values = []
            for _ in range(epochs):
                values.append(opt.param_groups[0]["lr"])
                opt.step()
                sched.step()
            out[str(epochs)][repr(lr0)] = values
    return {"keterangan": "lr selama epoch 1..E dari CosineAnnealingLR(T_max=E), step per epoch", "values": out}


def make_all(data_root: Path, split_file: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    t_all = time.time()

    shutil.copyfile(split_file, out / "split_seed0.json")

    ds_val = ImageFolder(data_root / "val", transform=build_eval_transform())
    items = [ds_val[i] for i in range(N_EVAL_TENSORS)]
    eval_x = torch.stack([x for x, _ in items])
    eval_files = [Path(p).relative_to(data_root).as_posix() for p, _ in ds_val.samples[:N_EVAL_TENSORS]]
    torch.save({"x": eval_x, "y": torch.tensor([y for _, y in items]), "files": eval_files}, out / "eval_tensors.pt")
    info["eval_tensors_x_sha256"] = tensor_sha256(eval_x)
    log("eval_tensors.pt selesai")

    set_seed(0)
    model = resnext50_32x4d(10)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(init_state, out / "init_state_seed0.pt")

    fixed_input = torch.randn(4, 3, 128, 128, generator=torch.Generator().manual_seed(0))
    torch.save(fixed_input, out / "fixed_input.pt")
    model.eval()
    with torch.no_grad():
        logits = model(fixed_input)
    torch.save(logits, out / "logits_ref.pt")
    info["logits_ref_abs_max"] = logits.abs().max().item()
    log("init_state_seed0.pt, fixed_input.pt, logits_ref.pt selesai")

    fb = fixed_batch(data_root, split_file, N_FIXED_BATCH)
    torch.save(fb, out / "fixed_batch.pt")
    info["fixed_batch_x_sha256"] = tensor_sha256(fb["x"])
    info["fixed_batch_y"] = fb["y"].tolist()
    log("fixed_batch.pt selesai")

    model.load_state_dict(init_state)
    model.train()
    opt = build_optimizer(model, SGD_LR)
    steps, losses = {}, []
    for k in (1, 2):
        t0 = time.time()
        loss, _ = train_step(model, fb["x"], fb["y"], opt)
        losses.append(loss)
        steps[f"step{k}"] = {n: v.detach().clone() for n, v in model.state_dict().items()}
        log(f"langkah SGD ke-{k}: loss {loss:.6f} ({time.time() - t0:.1f} detik)")
    torch.save({"lr": SGD_LR, "momentum": 0.9, "weight_decay": 5e-4, "mode": "train",
                "loss": losses, **steps}, out / "sgd_step_ref.pt")
    info["sgd_step_loss"] = losses

    write_json(out / "lr_schedule_ref.json", lr_schedule_ref())
    m1000 = resnext50_32x4d(1000)
    write_json(out / "complexity_ref.json", {
        "resnext50_32x4d": complexity_report(resnext50_32x4d(10)),
        "resnext26_32x4d": complexity_report(resnext26_32x4d(10)),
        "resnext50_32x4d_1000_kelas_224": {"params_total": count_params(m1000),
                                           "macs_total": count_macs(m1000, (1, 3, 224, 224))["total"]},
    })

    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "MANIFEST.json"
                   and not p.name.endswith(".tmp") and not p.name.startswith("."))
    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "torch_num_threads": torch.get_num_threads(),
        "device": "cpu",
        "files": {name: {"sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size}
                  for name in files},
        "pending": PENDING,
        "info": info,
        "seconds": round(time.time() - t_all, 1),
    }
    write_json(out / "MANIFEST.json", manifest)
    return manifest


def make_eval_fixtures(eval_path: Path, out: Path, source_label: str | None = None) -> dict:
    """preds_ref.json dan metrics_ref.json dari eval_val.json seed 0 (4.7, A11), lalu perbarui MANIFEST.json.

    Metrik dihitung ulang di CPU dengan compute_metrics dan harus sama dengan eval_val.json: top1 dan confusion
    matrix sama persis, f1_macro sampai 1e-12.
    """
    ev = read_json(eval_path)
    if ev.get("seed") != 0:
        raise ValueError(f"preds_ref.json harus dari model seed 0, berkas ini seed {ev.get('seed')}")
    preds = {"run_id": ev["run_id"], "seed": ev["seed"], "lr": ev["lr"], "weights_sha256": ev["weights_sha256"],
             "weights_epoch": ev["weights_epoch"], "n_images": ev["n_images"], "class_names": ev["class_names"],
             "files_sha256": ev["files_sha256"], "source": source_label or Path(eval_path).as_posix(),
             "y_true": ev["y_true"], "y_pred": ev["y_pred"]}
    m = compute_metrics(preds["y_true"], preds["y_pred"], len(preds["class_names"]))
    same = (m["top1"] == ev["top1"] and m["confusion_matrix"] == ev["confusion_matrix"]
            and abs(m["f1_macro"] - ev["f1_macro"]) < 1e-12 and m["n"] == ev["n_images"])
    if not same:
        raise ValueError("metrik hitung ulang di CPU tidak sama dengan eval_val.json")
    write_json(out / "preds_ref.json", preds)
    write_json(out / "metrics_ref.json", {"source": "preds_ref.json", "run_id": ev["run_id"], **m})
    manifest_path = out / "MANIFEST.json"
    manifest = read_json(manifest_path)
    for name in ("preds_ref.json", "metrics_ref.json"):
        manifest["files"][name] = {"sha256": sha256_file(out / name), "bytes": (out / name).stat().st_size}
        manifest.get("pending", {}).pop(name, None)
    manifest["info"]["preds_ref"] = {"run_id": ev["run_id"], "weights_sha256": ev["weights_sha256"],
                                     "top1": m["top1"], "f1_macro": m["f1_macro"],
                                     "created_utc": datetime.datetime.now(datetime.timezone.utc)
                                     .isoformat(timespec="seconds")}
    write_json(manifest_path, manifest)
    return {"top1": m["top1"], "f1_macro": m["f1_macro"], "n": m["n"], "manifest": manifest}


def check_dir(fixture_dir: Path, manifest_path: Path) -> list[dict]:
    manifest = read_json(manifest_path)
    checks = []
    for name, meta in manifest["files"].items():
        path = fixture_dir / name
        actual = sha256_file(path) if path.exists() else None
        checks.append({"name": name, "expected": meta["sha256"], "actual": actual, "ok": actual == meta["sha256"]})
    return checks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Buat atau cek fixture pembanding")
    p.add_argument("--data-root")
    p.add_argument("--split-file", default="splits/split_seed0.json")
    p.add_argument("--out-dir", default="bench/fixtures")
    p.add_argument("--check", action="store_true", help="cek sha256 berkas di --dir terhadap MANIFEST")
    p.add_argument("--dir", help="folder fixture yang dicek (bawaan --out-dir)")
    p.add_argument("--manifest", default="bench/fixtures/MANIFEST.json")
    p.add_argument("--out", help="mode --check: tulis hasil cek ke JSON ini")
    p.add_argument("--from-eval", help="Tahap 6: buat preds_ref.json dan metrics_ref.json dari eval_val.json seed 0")
    a = p.parse_args(argv)

    if a.from_eval:
        res = make_eval_fixtures(Path(a.from_eval), Path(a.out_dir))
        print(f"preds_ref.json dan metrics_ref.json ditulis ke {a.out_dir}: top1 {res['top1']}, "
              f"f1_macro {res['f1_macro']}, {res['n']} gambar. MANIFEST.json diperbarui")
        return 0

    if a.check:
        checks = check_dir(Path(a.dir or a.out_dir), Path(a.manifest))
        for c in checks:
            print(f"[{'LULUS' if c['ok'] else 'GAGAL'}] {c['name']}")
        ok = all(c["ok"] for c in checks)
        if a.out:
            write_json(a.out, {"ok": ok, "dir": str(a.dir or a.out_dir), "manifest": str(a.manifest),
                               "manifest_created_utc": read_json(a.manifest)["created_utc"], "checks": checks})
        return 0 if ok else 1

    if not a.data_root:
        p.error("--data-root wajib saat membuat fixture")
    manifest = make_all(Path(a.data_root), Path(a.split_file), Path(a.out_dir))
    for name, meta in manifest["files"].items():
        print(f"{name}: {meta['bytes']} byte, sha256 {meta['sha256'][:16]}...")
    print(f"MANIFEST ditulis ke {Path(a.out_dir) / 'MANIFEST.json'} ({manifest['seconds']} detik)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
