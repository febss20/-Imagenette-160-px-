"""Cek folder run sebelum hasilnya dipakai (RENCANA_IMPLEMENTASI Tahap 5 sampai 7, R6, R14, PRT-02).

Dipakai oleh select_lr.py (Tahap 5), evaluate_final.py (Tahap 6), dan ringkasan ablasi (Tahap 7).
Setiap cek ditulis sebagai {"name", "expected", "actual", "ok"}.
"""

from __future__ import annotations

from pathlib import Path

from rxnet.ablation.plan import LR_STAR, steps_per_epoch
from rxnet.common.io import read_csv_rows, read_json, sha256_file


def check_run(run_dir: str | Path, plan: dict, check_weights: bool = True, lr: float | None = None,
              require_selesai: bool = False) -> tuple[dict | None, list[dict]]:
    """Cek satu folder run terhadap satu baris RUN_PLAN.

    lr wajib diisi untuk baris yang lr-nya masih LR_STAR. require_selesai menolak status divergen
    (Tahap 6 hanya mengevaluasi run yang selesai).
    """
    run_dir = Path(run_dir)
    rid = plan["run_id"]
    want_lr = plan["lr"] if lr is None else lr
    if want_lr == LR_STAR:
        raise ValueError(f"{rid}: lr masih {LR_STAR}, isi argumen lr")
    checks: list[dict] = []

    def add(name, expected, actual, ok):
        checks.append({"name": f"{rid}: {name}", "expected": expected, "actual": actual, "ok": bool(ok)})

    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        add("run_summary.json ada", True, False, False)
        return None, checks
    s = read_json(summary_path)
    cfg = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    finals = ("selesai",) if require_selesai else ("selesai", "divergen")
    add("status final", " atau ".join(finals), s.get("status"), s.get("status") in finals)
    want = {"lr": want_lr, "seed": plan["seed"], "batch_size": plan["batch_size"], "epochs": plan["epochs"]}
    got = {k: cfg.get(k) for k in want}
    add("config sesuai rencana run", want, got, got == want)
    add("config_sha256 summary sama dengan config", cfg.get("config_sha256"), s.get("config_sha256"),
        cfg.get("config_sha256") == s.get("config_sha256"))
    sessions = s.get("sessions") or [{"commit": (s.get("git") or {}).get("commit"),
                                      "clean": (s.get("git") or {}).get("clean")}]
    add("working tree bersih di setiap sesi run (R14)", True, [x.get("clean") for x in sessions],
        all(x.get("clean") is True for x in sessions))

    if s.get("status") == "selesai":
        add("epoch selesai sama dengan epoch config", plan["epochs"], s.get("epochs_done"),
            s.get("epochs_done") == plan["epochs"])
        rows = read_csv_rows(run_dir / "epoch_log.csv")
        epochs = [int(r["epoch"]) for r in rows]
        expected_epochs = list(range(1, plan["epochs"] + 1))
        add("baris log berurutan tanpa ganda", f"epoch 1 sampai {plan['epochs']}",
            f"{len(epochs)} baris, epoch {epochs[:1]} sampai {epochs[-1:]}", epochs == expected_epochs)
        spe = steps_per_epoch(plan["batch_size"])
        steps = sorted({int(r["train_steps"]) for r in rows})
        add("langkah latih per epoch", [spe], steps, steps == [spe])
        last = rows[-1] if rows else {}
        same = bool(rows) and float(last["val_acc"]) == s["final"]["val_acc"] and \
            float(last["val_loss"]) == s["final"]["val_loss"]
        add("epoch terakhir log sama dengan run_summary", s["final"], {"val_acc": last.get("val_acc"),
            "val_loss": last.get("val_loss")}, same)
        add("selisih lr terhadap rumus cosine", "< 1e-12", s.get("lr_max_abs_diff"),
            s.get("lr_max_abs_diff") is not None and s["lr_max_abs_diff"] < 1e-12)
        weights = run_dir / "weights_final.pt"
        if check_weights:
            sha = sha256_file(weights) if weights.exists() else None
            add("weights_final.pt ada dan sha256 cocok (PRT-02)", s.get("weights_sha256"), sha,
                sha is not None and sha == s.get("weights_sha256"))
    return s, checks


def count_lines(path: str | Path) -> int | None:
    """Jumlah baris tidak kosong. None bila berkas belum ada."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
