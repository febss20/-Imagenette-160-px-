"""Klasifikasi gambar baru dengan model akhir (uji prediksi, di luar angka resmi Laporan).

Model akhir adalah run lr* seed 0, r04, dan r05. Bobot dimuat dari weights_final.pt dan sha256-nya wajib sama dengan
run_summary.json, supaya yang dipakai pasti model yang dievaluasi di Tahap 6. Gambar diproses dengan transformasi
eval yang sama dengan evaluasi (resize 146, center crop 128, normalisasi).

Hasil uji ini hanya demonstrasi. Angka resmi tetap hasil val/ di final_metrics.json. Gambar dari folder data
Imagenette (train/ dan val/) ditolak: val/ sudah dikunci untuk evaluasi akhir dan train/ sudah dilihat model.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps

from rxnet.common.io import read_json, sha256_file
from rxnet.data.transforms import build_eval_transform
from rxnet.model import build_model

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Nama umum kelas Imagenette, hanya label tampilan. Laporan hanya memakai nama folder (USULAN uji prediksi).
DISPLAY_NAMES = {
    "n01440764": "tench (ikan)", "n02102040": "English springer (anjing)", "n02979186": "cassette player",
    "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn", "n03417042": "garbage truck",
    "n03425413": "gas pump", "n03445777": "golf ball", "n03888257": "parachute",
}


def class_names_from_split(split_file: str | Path) -> list[str]:
    """Urutan kelas sama dengan ImageFolder saat latih (class_to_idx di split kanonik)."""
    c2i = read_json(split_file)["class_to_idx"]
    names = sorted(c2i, key=c2i.get)
    if [c2i[n] for n in names] != list(range(len(names))):
        raise ValueError("class_to_idx tidak berurutan 0 sampai N-1")
    return names


def load_final_model(weights: str | Path, summary_path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Muat satu model akhir. ValueError bila run belum selesai atau sha256 bobot tidak sama dengan run_summary."""
    s = read_json(summary_path)
    if s.get("status") != "selesai" or s.get("epochs_done") != s.get("epochs"):
        raise ValueError(f"{s.get('run_id')}: run belum selesai ({s.get('status')}, epoch {s.get('epochs_done')})")
    sha = sha256_file(weights)
    if sha != s.get("weights_sha256"):
        raise ValueError(f"{s.get('run_id')}: sha256 {Path(weights).name} tidak sama dengan run_summary.json")
    model = build_model(s["arch"], s.get("num_classes", 10))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device).eval()
    info = {"run_id": s["run_id"], "seed": s["seed"], "lr": s["lr"], "arch": s["arch"], "weights_sha256": sha,
            "weights_epoch": s["epochs_done"]}
    return model, info


def list_images(inputs: list[str | Path]) -> list[Path]:
    """Berkas gambar dari daftar berkas atau folder (tidak rekursif), urut nama."""
    out = []
    for p in map(Path, inputs):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            out.append(p)
        else:
            raise ValueError(f"{p}: bukan gambar ({', '.join(IMAGE_SUFFIXES)}) atau folder")
    if not out:
        raise ValueError("tidak ada gambar yang ditemukan")
    return out


def reject_dataset_images(paths: list[Path], data_roots: list[str | Path]) -> None:
    """ValueError bila ada gambar di dalam folder data Imagenette (train/ atau val/)."""
    roots = [Path(r).resolve() for r in data_roots if Path(r).exists()]
    bad = [str(p) for p in paths if any(p.resolve().is_relative_to(r) for r in roots)]
    if bad:
        raise ValueError(f"gambar dari folder data Imagenette tidak boleh dipakai: {bad[:3]}")


def load_image(path: str | Path) -> torch.Tensor:
    """Baca sebagai PIL RGB (N-03). Orientasi EXIF foto ponsel diluruskan dulu."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return build_eval_transform()(im)


@torch.no_grad()
def predict(models: list[tuple[torch.nn.Module, dict]], paths: list[Path], class_names: list[str], topk: int = 3,
            device: str = "cpu") -> list[dict]:
    """Top-k per model dan rata-rata probabilitas ketiga model untuk setiap gambar."""
    results = []
    for path in paths:
        x = load_image(path).unsqueeze(0).to(device)
        per_model, probs_all = [], []
        for model, info in models:
            probs = torch.softmax(model(x), dim=1)[0].cpu()
            probs_all.append(probs)
            per_model.append({"run_id": info["run_id"], "seed": info["seed"], "top": _top(probs, class_names, topk)})
        mean = torch.stack(probs_all).mean(0)
        top1 = [m["top"][0]["class"] for m in per_model]
        results.append({"image": str(path), "per_model": per_model, "mean": _top(mean, class_names, topk),
                        "agree": len(set(top1)) == 1, "top1_per_model": top1})
    return results


def _top(probs: torch.Tensor, class_names: list[str], k: int) -> list[dict]:
    p, i = probs.topk(min(k, len(class_names)))
    return [{"class": class_names[j], "name": DISPLAY_NAMES.get(class_names[j], class_names[j]), "prob": float(v)}
            for v, j in zip(p.tolist(), i.tolist())]
