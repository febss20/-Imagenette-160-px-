"""Buat configs/runs/rNN.json dari configs/base.json dan RUN_PLAN (RENCANA_IMPLEMENTASI 4.6, 4.8.2, Bagian 6).

Tanpa --lr-star hanya r01 sampai r03 (seleksi lr) yang dibuat. Sesudah lr* diketahui (Tahap 5), jalankan lagi dengan
--lr-star untuk r04 sampai r09. Berkas yang sudah ada tidak pernah diubah isinya.

Pemakaian (laptop):
    python scripts/make_run_configs.py
    python scripts/make_run_configs.py --lr-star 0.05
"""

from __future__ import annotations

import argparse
import sys

from rxnet.ablation import DEFAULT_RUNS_ROOT, make_run_configs
from rxnet.common.io import read_json


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Buat config run")
    p.add_argument("--base", default="configs/base.json")
    p.add_argument("--out", default="configs/runs")
    p.add_argument("--lr-star", type=float, default=None)
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    a = p.parse_args(argv)
    paths = make_run_configs(a.lr_star, read_json(a.base), a.out, a.runs_root)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
