"""Catat lingkungan eksekusi ke results/env.json (RENCANA_IMPLEMENTASI Subbab 1.3 dan 4.8.5).

Pemakaian:
    python -m rxnet.common.env --repo . --out results/env.json \
        --dataset-url URL --dataset-sha256 HEX
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata as md
import os
import platform
import subprocess
import sys

from rxnet.common.io import write_json

PACKAGES = ("torch", "torchvision", "numpy", "scikit-learn", "pandas", "matplotlib", "pillow")


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def git_info(repo_dir: str) -> dict:
    def run(*args: str) -> str | None:
        r = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "clean": None if status is None else status == "",
        "dirty_files": status.splitlines() if status else [],
    }


def cuda_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch_importable": False}
    info = {
        "torch_importable": True,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = torch.cuda.get_device_name(0)
        info["total_memory_gb"] = round(props.total_memory / 1e9, 2)
    return info


def collect_env(repo_dir: str = ".", dataset: dict | None = None) -> dict:
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "cuda": cuda_info(),
        "git": git_info(repo_dir),
        "dataset": dataset or {},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default=".")
    p.add_argument("--out", required=True)
    p.add_argument("--dataset-url")
    p.add_argument("--dataset-sha256")
    p.add_argument("--dataset-archive")
    a = p.parse_args(argv)
    dataset = {k: v for k, v in {
        "url": a.dataset_url, "sha256": a.dataset_sha256, "archive": a.dataset_archive,
    }.items() if v}
    env = collect_env(a.repo, dataset)
    write_json(a.out, env)
    print(f"env.json ditulis ke {a.out}")
    print(f"commit {env['git']['commit']} clean={env['git']['clean']}")
    print(f"GPU {env['cuda'].get('device_name')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
