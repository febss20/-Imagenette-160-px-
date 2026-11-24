"""Cek folder Imagenette 160 px hasil ekstraksi (RENCANA_IMPLEMENTASI Tahap 0, DAT-01, DAT-02).

Pemakaian:
    python scripts/prepare_data.py --root /content/data/imagenette2-160 --out data_check.json

Kode keluar 0 bila semua cek lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Jumlah gambar dari Laporan Subbab 6.5.1 (rujukan [14]).
EXPECTED_TRAIN = 9469
EXPECTED_VAL = 3925
EXPECTED_CLASSES = 10

# Sama dengan daftar ekstensi yang diterima ImageFolder di torchvision.
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def inventory(split_dir: Path) -> dict:
    """Hitung berkas gambar per subfolder kelas dengan aturan yang sama seperti ImageFolder."""
    classes = sorted(e.name for e in os.scandir(split_dir) if e.is_dir())
    per_class: dict[str, int] = {}
    other_files = 0
    for cls in classes:
        n = 0
        for dirpath, _, filenames in sorted(os.walk(split_dir / cls, followlinks=True)):
            for fname in sorted(filenames):
                if fname.lower().endswith(IMG_EXTENSIONS):
                    n += 1
                else:
                    other_files += 1
        per_class[cls] = n
    return {
        "classes": classes,
        "per_class": per_class,
        "total": sum(per_class.values()),
        "non_image_files": other_files,
    }


def check(root: Path, expect_train: int, expect_val: int, expect_classes: int) -> dict:
    checks: list[dict] = []

    def add(name: str, expected, actual) -> None:
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": expected == actual})

    splits = {}
    for split in ("train", "val"):
        d = root / split
        add(f"folder {split}/ ada", True, d.is_dir())
        splits[split] = inventory(d) if d.is_dir() else {"classes": [], "per_class": {}, "total": 0}

    tr, va = splits["train"], splits["val"]
    add("jumlah kelas train/", expect_classes, len(tr["classes"]))
    add("jumlah kelas val/", expect_classes, len(va["classes"]))
    add("nama kelas train/ dan val/ sama", True, tr["classes"] == va["classes"])
    add("jumlah gambar train/", expect_train, tr["total"])
    add("jumlah gambar val/", expect_val, va["total"])
    add("tidak ada kelas kosong", True, all(v > 0 for s in (tr, va) for v in s["per_class"].values()))

    return {
        "root": str(root),
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "class_to_idx": {c: i for i, c in enumerate(tr["classes"])},
        "train": tr,
        "val": va,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cek folder Imagenette 160 px")
    p.add_argument("--root", required=True, help="folder yang berisi train/ dan val/")
    p.add_argument("--out", help="path JSON hasil cek")
    p.add_argument("--expect-train", type=int, default=EXPECTED_TRAIN)
    p.add_argument("--expect-val", type=int, default=EXPECTED_VAL)
    p.add_argument("--expect-classes", type=int, default=EXPECTED_CLASSES)
    a = p.parse_args(argv)

    report = check(Path(a.root), a.expect_train, a.expect_val, a.expect_classes)
    for c in report["checks"]:
        status = "LULUS" if c["ok"] else "GAGAL"
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"hasil ditulis ke {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
