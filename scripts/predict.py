"""Klasifikasi gambar baru dengan ketiga model akhir (uji prediksi, bukan angka resmi Laporan).

Model akhir dibaca dari lr_selection.json: run lr* seed 0, r04, dan r05. Bobot ada di <weights-dir>/<run_id>/
weights_final.pt dan sha256-nya dicek terhadap <summaries-dir>/<run_id>/run_summary.json. Gambar dari folder data
Imagenette ditolak. Keluaran per gambar: top-k rata-rata probabilitas ketiga model, top-k per model, dan apakah
ketiga model sepakat pada kelas teratas.

Pemakaian:
    laptop: python scripts/predict.py gambar_uji --weights-dir weights --out results_uji.json
    Colab:  python scripts/predict.py /content/uji --weights-dir /content/drive/MyDrive/imagenette_rx/runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from rxnet.ablation import RUN_PLAN
from rxnet.common.io import read_json, write_json
from rxnet.evaluation.predict import (class_names_from_split, list_images, load_final_model, predict,
                                      reject_dataset_images)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOTS = [str(REPO / "data" / "imagenette2-160"), "/content/data/imagenette2-160"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Klasifikasi gambar baru dengan tiga model akhir")
    p.add_argument("inputs", nargs="+", help="berkas gambar atau folder berisi gambar")
    p.add_argument("--weights-dir", required=True, help="folder berisi <run_id>/weights_final.pt")
    p.add_argument("--summaries-dir", default=str(REPO / "results" / "runs"))
    p.add_argument("--lr-selection", default=str(REPO / "results" / "lr_selection.json"))
    p.add_argument("--split-file", default=str(REPO / "splits" / "split_seed0.json"))
    p.add_argument("--data-root", action="append", help="folder data Imagenette yang gambarnya ditolak")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="simpan hasil ke JSON")
    a = p.parse_args(argv)

    try:
        sel = read_json(a.lr_selection)
        if sel.get("ok") is not True:
            raise ValueError("lr_selection.json belum lulus")
        run_ids = [sel["seed0_run_id"]] + [r["run_id"] for r in RUN_PLAN if r["stage"] == "final"]
        class_names = class_names_from_split(a.split_file)
        paths = list_images(a.inputs)
        reject_dataset_images(paths, a.data_root or DEFAULT_DATA_ROOTS)
        models = [load_final_model(Path(a.weights_dir) / rid / "weights_final.pt",
                                   Path(a.summaries_dir) / rid / "run_summary.json", a.device) for rid in run_ids]
    except (ValueError, FileNotFoundError, KeyError) as e:
        print("uji prediksi gagal:", e)
        return 1

    names = ", ".join(f"{i['run_id']} seed {i['seed']}" for _, i in models)
    print(f"model: {names}, perangkat {a.device}, {len(paths)} gambar")
    results = predict(models, paths, class_names, a.topk, a.device)
    for r in results:
        print(f"\n{Path(r['image']).name}  ({'ketiga model sepakat' if r['agree'] else 'model tidak sepakat'})")
        for k, t in enumerate(r["mean"], 1):
            print(f"  {k}. {t['class']} {t['name']:<26} {t['prob']:.3f}")
        print("  per model: " + ", ".join(f"{m['run_id']} {m['top'][0]['class']} {m['top'][0]['prob']:.3f}"
                                         for m in r["per_model"]))
    if a.out:
        write_json(a.out, {"keterangan": "Uji prediksi gambar baru, bukan angka resmi Laporan. Angka resmi ada di "
                                         "final_metrics.json (val/).",
                           "models": [i for _, i in models], "class_names": class_names, "topk": a.topk,
                           "device": a.device, "results": results})
        print(f"\nhasil ditulis ke {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
