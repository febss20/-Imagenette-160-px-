"""Cek kebersihan repo (RENCANA_IMPLEMENTASI Tahap 0, R13, R15, batasan model jadi).

Yang dicek pada berkas yang dilacak git ditambah berkas baru yang belum diabaikan:
1. Tidak ada berkas besar terlarang (.pt, .pth, .tgz, dan sejenisnya) atau isi folder /data/.
2. Tidak ada pemakaian model jadi dari torchvision di src/, scripts/, dan notebooks/.
3. Tidak ada token GitHub di berkas mana pun.
4. .git/config tidak menyimpan kredensial.

Pemakaian:
    python scripts/check_repo.py --repo .
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

BLOCKED_SUFFIXES = (".pt", ".pth", ".ckpt", ".tgz", ".tar", ".gz", ".zip")
IMPORT_SCAN_DIRS = ("src/", "scripts/", "notebooks/")

# Pola ditulis supaya tidak cocok dengan teks sumber berkas ini sendiri.
FORBIDDEN_IMPORT = re.compile(
    r"torchvision\s*\.\s*models|from\s+torchvision\s+import\s+[^\n]*\bmodels\b"
)
TOKEN_PATTERN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")
CREDENTIAL_URL = re.compile(r"https?://[^/\s@]+@github\.com")


def candidate_files(repo: Path) -> list[str]:
    r = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return sorted(set(line for line in r.stdout.splitlines() if line))


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def run_checks(repo: Path) -> list[dict]:
    files = candidate_files(repo)
    blocked = [f for f in files if f.lower().endswith(BLOCKED_SUFFIXES) or f.startswith("data/")]
    forbidden, tokens = [], []
    for f in files:
        text = read_text(repo / f)
        if text is None:
            continue
        if f.startswith(IMPORT_SCAN_DIRS) and FORBIDDEN_IMPORT.search(text):
            forbidden.append(f)
        if TOKEN_PATTERN.search(text):
            tokens.append(f)
    git_config = read_text(repo / ".git" / "config") or ""
    config_leak = bool(TOKEN_PATTERN.search(git_config) or CREDENTIAL_URL.search(git_config))
    return [
        {"name": "tidak ada berkas besar terlarang", "ok": not blocked, "detail": blocked},
        {"name": "tidak ada model jadi torchvision", "ok": not forbidden, "detail": forbidden},
        {"name": "tidak ada token GitHub di berkas", "ok": not tokens, "detail": tokens},
        {"name": ".git/config tanpa kredensial", "ok": not config_leak, "detail": []},
        {"name": "jumlah berkas yang dicek", "ok": True, "detail": [str(len(files))]},
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cek kebersihan repo")
    p.add_argument("--repo", default=".")
    a = p.parse_args(argv)
    results = run_checks(Path(a.repo))
    for c in results:
        status = "LULUS" if c["ok"] else "GAGAL"
        detail = f" {c['detail']}" if c["detail"] else ""
        print(f"[{status}] {c['name']}{detail}")
    return 0 if all(c["ok"] for c in results) else 1


if __name__ == "__main__":
    sys.exit(main())
