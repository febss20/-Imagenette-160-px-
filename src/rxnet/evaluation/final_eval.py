"""Evaluasi akhir di val/ dan ringkasan 3 seed (RENCANA_IMPLEMENTASI 4.5, Tahap 6, PRT-04, PRT-05, R10, N-08, N-09).

Aturan akses val/ (R10):
- val/ hanya dibaca lewat evaluate_final, satu kali per model akhir, memakai bobot epoch terakhir (weights_final.pt).
- Sebelum gambar val/ dibaca, satu baris dicatat ke val_access_log.jsonl. Daftar berkas dan jumlah gambar dicek
  lebih dulu tanpa membaca gambar, supaya salah path data tidak menghabiskan satu akses.
- Bila eval_val.json sudah ada dan cocok dengan log, hasil lama dikembalikan dan val/ tidak dibaca lagi.
- Bila log sudah memuat run itu tetapi eval_val.json tidak ada (sesi putus di tengah evaluasi), evaluasi ditolak
  dan dibahas dengan pemilik repo, karena evaluasi ulang menambah akses kedua.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

import torch

from rxnet.common.io import read_json, sha256_file, write_json
from rxnet.common.registry import resolve_impl
from rxnet.evaluation.metrics import aggregate_seeds, compute_metrics, sum_matrices
from rxnet.train.engine import evaluate_loader

VAL_N_IMAGES = 3925  # DAT-02
TEST_BATCH = 64  # N-14: loader uji selalu B = 64 [L Alg 6.4 b15]
EVAL_FILE = "eval_val.json"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_access_log(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append_access(path: str | Path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()


def files_sha256(dataset, data_root: str | Path) -> str:
    """sha256 dari daftar path relatif val/ (urutan loader), untuk memastikan urutan y_true sama antarmesin."""
    root = Path(data_root)
    rel = [Path(p).relative_to(root).as_posix() for p, _ in dataset.samples]
    return hashlib.sha256("\n".join(rel).encode("utf-8")).hexdigest()


def evaluate_final(run_dir: str | Path, data_root: str | Path, log_path: str | Path, *,
                   expected_n: int = VAL_N_IMAGES, batch_size: int = TEST_BATCH, num_workers: int | None = None,
                   device: str | None = None, split_file: str | Path | None = None, extra: dict | None = None,
                   log=print) -> dict:
    """Evaluasi satu model akhir di val/ lalu tulis eval_val.json di run_dir. Mengembalikan isi berkas itu."""
    run_dir = Path(run_dir)
    summary = read_json(run_dir / "run_summary.json")
    cfg = read_json(run_dir / "config.json")
    rid = cfg["run_id"]
    if summary.get("status") != "selesai" or summary.get("epochs_done") != cfg["epochs"]:
        raise ValueError(f"{rid}: hanya run selesai {cfg['epochs']} epoch yang dievaluasi (PRT-04), "
                         f"status {summary.get('status')}, epoch {summary.get('epochs_done')}")
    weights = run_dir / "weights_final.pt"
    sha = sha256_file(weights)
    if sha != summary.get("weights_sha256"):
        raise ValueError(f"{rid}: sha256 weights_final.pt tidak cocok dengan run_summary.json")

    entries = [e for e in read_access_log(log_path) if e.get("run_id") == rid]
    out_path = run_dir / EVAL_FILE
    if out_path.exists():
        prev = read_json(out_path)
        if len(entries) == 1 and entries[0].get("weights_sha256") == sha and prev.get("weights_sha256") == sha:
            log(f"[{rid}] sudah dievaluasi, val/ tidak dibaca lagi")
            return prev
        raise RuntimeError(f"{rid}: {EVAL_FILE} ada tetapi log akses val/ tidak cocok ({len(entries)} baris)")
    if entries:
        raise RuntimeError(f"{rid}: log akses val/ sudah memuat run ini tetapi {EVAL_FILE} tidak ada. "
                           "val/ tidak dibaca ulang. Bahas dengan pemilik repo")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    impl = resolve_impl({k: v for k, v in (cfg.get("impl") or {}).items() if k in ("data", "model")})
    loader = impl["data"].build_test_loader(data_root, batch_size=batch_size, num_workers=num_workers)
    ds = loader.dataset
    if len(ds) != expected_n:
        raise ValueError(f"{rid}: val/ berisi {len(ds)} gambar, seharusnya {expected_n} (DAT-02). val/ belum dibaca")
    split_file = split_file or cfg["data"]["split_file"]
    if Path(split_file).exists():
        split_c2i = read_json(split_file)["class_to_idx"]
        if ds.class_to_idx != split_c2i:
            raise ValueError(f"{rid}: class_to_idx val/ berbeda dengan berkas split. val/ belum dibaca")
    model = getattr(impl["model"], cfg["arch"])(cfg["num_classes"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(dev)

    entry = {"utc": _now(), "run_id": rid, "seed": cfg["seed"], "lr": cfg["lr"], "weights_sha256": sha,
             "weights_epoch": summary["epochs_done"], "purpose": "evaluasi akhir (PRT-04)", **(extra or {})}
    _append_access(log_path, entry)
    log(f"[{rid}] akses val/ dicatat, evaluasi {len(ds)} gambar")

    res = evaluate_loader(model, loader, dev)
    m = compute_metrics(res["y_true"], res["y_pred"], cfg["num_classes"])
    if m["n"] != expected_n or abs(m["top1"] - res["acc"]) > 0:
        raise RuntimeError(f"{rid}: jumlah gambar atau akurasi tidak konsisten")
    result = {
        "run_id": rid, "seed": cfg["seed"], "lr": cfg["lr"], "arch": cfg["arch"], "batch_size_train": cfg["batch_size"],
        "n_images": m["n"], "correct": m["correct"], "top1": m["top1"], "f1_macro": m["f1_macro"], "loss": res["loss"],
        "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"], "class_names": list(ds.classes),
        "weights_epoch": summary["epochs_done"], "weights_sha256": sha, "files_sha256": files_sha256(ds, data_root),
        "test_batch_size": batch_size, "time_s": res["time_s"], "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "access_utc": entry["utc"], "utc": _now(), **(extra or {}),
        "y_true": res["y_true"], "y_pred": res["y_pred"],
    }
    write_json(out_path, result)
    log(f"[{rid}] top1 {m['top1']:.4f}, f1_macro {m['f1_macro']:.4f}, ditulis ke {out_path}")
    return result


def summarize_final(evals: list[dict], summaries: list[dict], lr_star: float) -> dict:
    """Isi final_metrics.json dari eval_val.json dan run_summary.json ketiga seed (4.8.5, TEMUAN-07, N-08, N-09)."""
    evals = sorted(evals, key=lambda e: e["seed"])
    by_run = {s["run_id"]: s for s in summaries}
    seeds = [e["seed"] for e in evals]
    if sorted(seeds) != [0, 1, 2] or len({e["run_id"] for e in evals}) != 3:
        raise ValueError(f"butuh tepat 3 model akhir seed 0, 1, 2, ada seed {seeds}")
    for e in evals:
        s = by_run[e["run_id"]]
        if e["lr"] != lr_star or s["lr"] != lr_star:
            raise ValueError(f"{e['run_id']}: lr {e['lr']} bukan lr* {lr_star}")
        if e["weights_sha256"] != s["weights_sha256"]:
            raise ValueError(f"{e['run_id']}: sha256 bobot eval_val.json berbeda dengan run_summary.json")
    names = evals[0]["class_names"]
    if any(e["class_names"] != names for e in evals):
        raise ValueError("class_names berbeda antar-seed")
    if len({e["files_sha256"] for e in evals}) != 1:
        raise ValueError("daftar berkas val/ berbeda antar-seed")
    vals = [by_run[e["run_id"]] for e in evals]
    k = len(names)
    return {
        "lr_star": lr_star,
        "run_ids": [e["run_id"] for e in evals],
        "seeds": seeds,
        "n_images": evals[0]["n_images"],
        "weights_epoch": [e["weights_epoch"] for e in evals],
        "top1": aggregate_seeds([e["top1"] for e in evals]),
        "f1_macro": aggregate_seeds([e["f1_macro"] for e in evals]),
        "val_internal_acc_last": aggregate_seeds([s["final"]["val_acc"] for s in vals]),
        "val_internal_loss_last": aggregate_seeds([s["final"]["val_loss"] for s in vals]),
        "mean_t_epoch_s": aggregate_seeds([s["time"]["mean_t_epoch_s"] for s in vals]),
        "per_class_f1_mean": {names[c]: sum(e["per_class"][str(c)]["f1"] for e in evals) / len(evals)
                              for c in range(k)},
        "class_names": names,
        "confusion_matrix_per_seed": {str(e["seed"]): e["confusion_matrix"] for e in evals},
        "confusion_matrix_sum": sum_matrices([e["confusion_matrix"] for e in evals]),
        "weights_sha256": {e["run_id"]: e["weights_sha256"] for e in evals},
        "files_sha256": evals[0]["files_sha256"],
        "keterangan": "sd adalah simpangan baku sampel ddof = 1 (N-08). val_internal_acc_last adalah sd untuk aturan "
                      "baca ablasi (TEMUAN-07). Confusion matrix baris = label, kolom = prediksi (N-09).",
    }
