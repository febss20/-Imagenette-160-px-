"""Satu run pelatihan lengkap dengan resume (RENCANA_IMPLEMENTASI 4.4, 4.8.2 sampai 4.8.4, Algoritma 6.4 baris 1 sampai 13).

Urutan per epoch e = 1..E:
    seed ulang generator loader latih (seed, e), latih satu epoch, validasi internal,
    scheduler.step(), tulis satu baris epoch_log.csv, simpan ckpt_last.pt, perbarui run_summary.json.
Baris log ditulis sebelum checkpoint. Saat resume, baris dengan epoch lebih besar dari epoch checkpoint
dibuang, sehingga log tidak pernah memuat baris ganda maupun bolong.

Berkas di out_dir: config.json, epoch_log.csv, ckpt_last.pt, run_summary.json, weights_final.pt.
"""

from __future__ import annotations

import copy
import datetime
import math
import time
from pathlib import Path

import torch

from rxnet.common.env import git_info, package_versions
from rxnet.common.io import (
    append_csv_row,
    canonical_json_sha256,
    read_csv_rows,
    read_json,
    sha256_file,
    write_csv_rows,
    write_json,
)
from rxnet.common.registry import resolve_impl
from rxnet.train.checkpoint import load_checkpoint, save_checkpoint
from rxnet.train.engine import evaluate_loader, train_one_epoch
from rxnet.train.optim import build_optimizer, build_scheduler, lr_at_epoch
from rxnet.train.seed import get_rng_state, set_rng_state, set_seed

LOG_FIELDS = ["run_id", "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "train_steps",
              "t_train_s", "t_val_s", "t_epoch_s", "gpu_mem_peak_mb", "timestamp_utc"]
REQUIRED = ("run_id", "arch", "num_classes", "lr", "epochs", "batch_size", "seed", "optimizer",
            "scheduler", "data")
# Kunci yang tidak memengaruhi hasil, tidak ikut sha256 config (lokasi berkas dan jumlah worker).
RUNTIME_KEYS = ("out_dir", "device", "config_sha256")
RUNTIME_DATA_KEYS = ("root", "num_workers")
FINAL_STATUSES = ("selesai", "divergen")


def config_sha256(cfg: dict) -> str:
    c = copy.deepcopy(cfg)
    for k in RUNTIME_KEYS:
        c.pop(k, None)
    for k in RUNTIME_DATA_KEYS:
        c.get("data", {}).pop(k, None)
    return canonical_json_sha256(c)


def validate_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config tidak lengkap: {missing}")
    empty = [k for k in ("run_id", "lr", "epochs", "batch_size", "seed") if cfg[k] is None]
    if empty:
        raise ValueError(f"nilai config masih kosong: {empty}")
    if cfg["scheduler"].get("t_max", cfg["epochs"]) != cfg["epochs"]:
        raise ValueError("scheduler.t_max harus sama dengan epochs (TRN-03, ABL-03)")
    if cfg["scheduler"].get("name", "cosine") != "cosine" or cfg["scheduler"].get("step", "per_epoch") != "per_epoch":
        raise ValueError("hanya cosine dengan step per_epoch yang didukung")
    if cfg["optimizer"].get("name", "sgd") != "sgd":
        raise ValueError("hanya SGD yang didukung (TRN-01)")
    if cfg.get("precision", "fp32") != "fp32":
        raise ValueError("hanya FP32 yang didukung (TRN-08)")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _fmt(v) -> str:
    return "" if v is None else (repr(v) if isinstance(v, float) else str(v))


def _summary(cfg, out_dir, status, rows, extra) -> dict:
    last = rows[-1] if rows else {}
    t_epochs = [float(r["t_epoch_s"]) for r in rows if r.get("t_epoch_s") not in ("", None)]

    def f(key):
        v = last.get(key, "")
        return float(v) if v not in ("", None) else None

    return {
        "run_id": cfg["run_id"],
        "status": status,
        "epochs_done": extra.pop("epochs_done"),
        "epochs": cfg["epochs"],
        "lr": cfg["lr"], "seed": cfg["seed"], "batch_size": cfg["batch_size"], "arch": cfg["arch"],
        "final": {"val_acc": f("val_acc"), "val_loss": f("val_loss"),
                  "train_acc": f("train_acc"), "train_loss": f("train_loss")},
        "time": {"mean_t_epoch_s": sum(t_epochs) / len(t_epochs) if t_epochs else None,
                 "total_s": sum(t_epochs), "n_resume": extra.pop("n_resume")},
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "torchvision": package_versions(("torchvision",))["torchvision"],
        **extra,
        "updated_utc": _now(),
    }


def run_training(cfg: dict, out_dir: str | None = None, resume: bool = True,
                 stop_after: int | None = None, repo_dir: str | None = None, log=print) -> dict:
    """Jalankan atau lanjutkan satu run. stop_after menghentikan run setelah epoch itu (uji resume)."""
    validate_config(cfg)
    out = Path(out_dir or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cfg_sha = config_sha256(cfg)
    paths = {k: out / v for k, v in {"config": "config.json", "log": "epoch_log.csv", "ckpt": "ckpt_last.pt",
                                     "summary": "run_summary.json", "weights": "weights_final.pt"}.items()}

    if paths["config"].exists():
        old = read_json(paths["config"])
        if config_sha256(old) != cfg_sha:
            raise ValueError(f"config berbeda dengan {paths['config']}. Pakai out_dir lain untuk config baru")
    write_json(paths["config"], {**cfg, "config_sha256": cfg_sha})

    if resume and paths["summary"].exists():
        prev = read_json(paths["summary"])
        if prev.get("status") in FINAL_STATUSES and prev.get("config_sha256") == cfg_sha:
            log(f"[{cfg['run_id']}] sudah berstatus {prev['status']}, tidak dijalankan ulang")
            return prev

    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    cudnn = {"benchmark": bool(cfg.get("cudnn_benchmark", True)), "deterministic": False}  # N-12
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = cudnn["benchmark"]
        torch.backends.cudnn.deterministic = cudnn["deterministic"]

    impl = resolve_impl({k: v for k, v in (cfg.get("impl") or {}).items() if k in ("data", "model")})
    seed, epochs, lr0 = cfg["seed"], cfg["epochs"], cfg["lr"]
    set_seed(seed)
    model = getattr(impl["model"], cfg["arch"])(cfg["num_classes"]).to(device)

    d = cfg["data"]
    size_kwargs = {}
    if d.get("img_size", 128) != 128 or d.get("resize_eval", 146) != 146:
        size_kwargs = {"img_size": d["img_size"], "resize_eval": d["resize_eval"]}
    loaders = impl["data"].build_loaders(d["root"], d["split_file"], cfg["batch_size"], seed,
                                         num_workers=d.get("num_workers"), **size_kwargs)

    o = cfg["optimizer"]
    optimizer = build_optimizer(model, lr0, o.get("momentum", 0.9), o.get("weight_decay", 5e-4),
                                o.get("nesterov", False))
    scheduler = build_scheduler(optimizer, epochs, cfg["scheduler"].get("eta_min", 0.0))

    start, n_resume, ckpt_info = 1, 0, {"size_bytes": None, "save_s": []}
    if paths["ckpt"].exists():
        if not resume:
            raise FileExistsError(f"{paths['ckpt']} sudah ada. Pakai resume=True atau out_dir lain")
        state = load_checkpoint(paths["ckpt"], map_location=device)
        if state["config_sha256"] != cfg_sha:
            raise ValueError("config_sha256 checkpoint berbeda dengan config sekarang")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"])
        start = state["epoch"] + 1
        n_resume = state.get("n_resume", 0) + 1
        ckpt_info = state.get("ckpt_info", ckpt_info)
        log(f"[{cfg['run_id']}] lanjut dari epoch {start} (resume ke-{n_resume})")

    rows = [r for r in read_csv_rows(paths["log"]) if int(r["epoch"]) < start]
    write_csv_rows(paths["log"], LOG_FIELDS, rows)

    git = git_info(repo_dir) if repo_dir else None
    # Satu catatan per pemanggilan (sesi), disimpan di checkpoint supaya commit setiap sesi tetap terlacak (R14).
    ckpt_info.setdefault("sessions", []).append({
        "start_epoch": start, "commit": git["commit"] if git else None,
        "clean": git["clean"] if git else None, "utc": _now()})
    lr_diffs = [float(r["lr"]) - lr_at_epoch(lr0, int(r["epoch"]), epochs) for r in rows]
    base_extra = {"config_sha256": cfg_sha, "git": git, "device": str(device), "cudnn": cudnn}

    def write_summary(status, epochs_done, weights=None):
        extra = {**base_extra, "epochs_done": epochs_done, "n_resume": n_resume,
                 "lr_max_abs_diff": max((abs(x) for x in lr_diffs), default=0.0),
                 "checkpoint": {"size_bytes": ckpt_info["size_bytes"],
                                "mean_save_s": (sum(ckpt_info["save_s"]) / len(ckpt_info["save_s"])
                                                if ckpt_info["save_s"] else None)},
                 "sessions": ckpt_info["sessions"],
                 "weights_final": "weights_final.pt" if weights else None, "weights_sha256": weights}
        summary = _summary(cfg, out, status, read_csv_rows(paths["log"]), extra)
        write_json(paths["summary"], summary)
        return summary

    status, done = "terputus", start - 1
    for epoch in range(start, epochs + 1):
        impl["data"].set_loader_epoch(loaders["train"], seed, epoch)
        lr_now = optimizer.param_groups[0]["lr"]
        lr_diffs.append(lr_now - lr_at_epoch(lr0, epoch, epochs))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        tr = train_one_epoch(model, loaders["train"], optimizer, device)
        va = None if tr["diverged"] else evaluate_loader(model, loaders["val_internal"], device)
        diverged = tr["diverged"] or not math.isfinite(va["loss"])
        mem = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None
        row = {"run_id": cfg["run_id"], "epoch": epoch, "lr": _fmt(lr_now),
               "train_loss": _fmt(tr["loss"]), "train_acc": _fmt(tr["acc"]),
               "val_loss": _fmt(va["loss"]) if va else "nan", "val_acc": _fmt(va["acc"]) if va else "nan",
               "train_steps": tr["steps"], "t_train_s": _fmt(tr["time_s"]),
               "t_val_s": _fmt(va["time_s"]) if va else "", "gpu_mem_peak_mb": _fmt(mem),
               "t_epoch_s": _fmt(tr["time_s"] + va["time_s"]) if va else "", "timestamp_utc": _now()}
        append_csv_row(paths["log"], LOG_FIELDS, row)
        log(f"[{cfg['run_id']}] epoch {epoch}/{epochs} lr {lr_now:.6g} loss {tr['loss']:.4f} "
            f"acc {tr['acc']:.4f} val_acc {row['val_acc']} t {row['t_epoch_s']}")
        if diverged:
            status = "divergen"
            log(f"[{cfg['run_id']}] loss tidak berhingga pada epoch {epoch}, run dihentikan (R6)")
            break

        scheduler.step()
        t0 = time.perf_counter()
        ckpt_info["size_bytes"] = save_checkpoint(paths["ckpt"], {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "rng": get_rng_state(),
            "config": cfg, "config_sha256": cfg_sha, "n_resume": n_resume, "ckpt_info": ckpt_info})
        ckpt_info["save_s"].append(time.perf_counter() - t0)
        done = epoch
        write_summary("terputus", done)
        if stop_after is not None and epoch >= stop_after and epoch < epochs:
            log(f"[{cfg['run_id']}] dihentikan setelah epoch {epoch} (stop_after)")
            return write_summary("terputus", done)

    if status == "divergen":
        return write_summary("divergen", done)

    torch.save(model.state_dict(), paths["weights"])
    return write_summary("selesai", done, weights=sha256_file(paths["weights"]))
