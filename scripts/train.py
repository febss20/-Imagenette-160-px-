"""Jalankan atau lanjutkan satu run resmi (RENCANA_IMPLEMENTASI Tahap 5 sampai 7, 4.4, R2, R14).

Run resmi ditolak bila working tree repo tidak bersih (R14). Hash commit dan status working tree dicatat di
run_summary.json lewat run_training. Resume berjalan otomatis dari ckpt_last.pt di out_dir. Run yang sudah
berstatus selesai atau divergen tidak dijalankan ulang.

Path relatif di config (data.split_file) dibaca relatif terhadap --repo-dir.

Pemakaian (Colab):
    python scripts/train.py --config configs/runs/r01.json --repo-dir /content/repo
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rxnet.common.env import git_info
from rxnet.common.io import read_json
from rxnet.train import run_training


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Satu run pelatihan")
    p.add_argument("--config", required=True)
    p.add_argument("--repo-dir", default=".")
    p.add_argument("--data-root", help="ganti data.root (tidak ikut config_sha256)")
    p.add_argument("--out-dir", help="ganti out_dir (tidak ikut config_sha256)")
    p.add_argument("--num-workers", type=int, help="ganti data.num_workers (tidak ikut config_sha256)")
    p.add_argument("--device")
    p.add_argument("--allow-dirty", action="store_true", help="hanya untuk uji, bukan run resmi")
    a = p.parse_args(argv)

    repo = Path(a.repo_dir).resolve()
    cfg = read_json(a.config)
    if a.data_root:
        cfg["data"]["root"] = a.data_root
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    if a.out_dir:
        cfg["out_dir"] = a.out_dir
    if a.device:
        cfg["device"] = a.device

    git = git_info(str(repo))
    if git["clean"] is not True:
        if not a.allow_dirty:
            print(f"[{cfg['run_id']}] DITOLAK: working tree tidak bersih atau bukan repo git (R14). "
                  f"commit {git['commit']}, berkas berubah {git['dirty_files']}")
            return 3
        print(f"[{cfg['run_id']}] PERINGATAN: working tree tidak bersih, run ini bukan run resmi")
    print(f"[{cfg['run_id']}] commit {git['commit']}, out_dir {cfg['out_dir']}")

    os.chdir(repo)
    summary = run_training(cfg, resume=True, repo_dir=str(repo))
    print(f"[{cfg['run_id']}] status {summary['status']}, epoch {summary['epochs_done']}/{summary['epochs']}, "
          f"val_acc terakhir {summary['final']['val_acc']}, val_loss terakhir {summary['final']['val_loss']}")
    return 0 if summary["status"] in ("selesai", "divergen") else 1


if __name__ == "__main__":
    sys.exit(main())
