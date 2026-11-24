"""Kompleksitas, waktu inferensi, waktu langkah latih, dan memori (RENCANA_IMPLEMENTASI Tahap 4, 4.8.5, N-10).

Isi results/complexity.json:
1. Bagian statis ResNeXt-50 dan ResNeXt-26: parameter, MACs, bentuk peta fitur, bidang reseptif (dihitung di CPU).
2. Waktu inferensi batch 1 (20 pemanasan, 200 iterasi terukur) untuk kedua arsitektur.
3. Waktu langkah latih dan memori untuk ResNeXt-50 B = 32, 64, 128 dan ResNeXt-26 B = 64, dengan input acak
   yang sudah berada di GPU. B = 128 diukur paling akhir supaya OOM (R7) tidak menghalangi pengukuran lain.

Pembanding Laporan [L 6.6]: detik per batch = 6 x MACs x B / 1,62e12, memori = elemen aktivasi aturan Laporan x 4 x B
ditambah parameter x 12 byte (Lampiran A.3, A.4). Angka yang tertulis di Laporan juga dicantumkan.

Pemakaian (Colab):
    python scripts/bench_complexity.py --device cuda --out /content/drive/MyDrive/imagenette_rx/results/complexity.json
"""

from __future__ import annotations

import argparse
import gc
import math
import sys

import torch

from rxnet.common.io import write_json
from rxnet.evaluation import complexity_report, count_params, measure_inference, measure_train_step
from rxnet.model import build_model
from rxnet.train import set_seed

ARCHS = ("resnext50_32x4d", "resnext26_32x4d")
DEFAULT_TRAIN = "resnext50_32x4d:64,resnext50_32x4d:32,resnext26_32x4d:64,resnext50_32x4d:128"

# KOM-01: T4 puncak FP32 8,1 TFLOPS, pemanfaatan 20% (asumsi kelompok) = 1,62 TFLOPS [L 6.6].
T4_PEAK_TFLOPS = 8.1
REPORT_TFLOPS = 1.62
# Lampiran A.3: elemen aktivasi per citra menurut aturan Laporan (tiga simpanan per konvolusi).
REPORT_ACT_ELEMENTS = {"resnext50_32x4d": 13_680_640, "resnext26_32x4d": 8_765_440}
# Angka yang tertulis di Laporan [L 6.6], [L Tab 6.7], [L Tab 6.8].
REPORT_STATED = {
    "resnext50_32x4d:64": {"s_per_batch": 0.33, "mem_gb": 3.8},
    "resnext50_32x4d:128": {"s_per_batch": None, "mem_gb": 7.3},
    "resnext26_32x4d:64": {"s_per_batch": 0.19, "mem_gb": 2.4},
}
# Nilai statis yang harus sama persis (Tahap 2, Lampiran A).
EXPECTED_STATIC = {
    "resnext50_32x4d": {"params_total": 23_000_394, "macs_total": 1_380_732_928, "receptive_field": 427},
    "resnext26_32x4d": {"params_total": 13_360_970, "macs_total": 806_113_280, "receptive_field": 195},
}


def parse_configs(text: str) -> list[tuple[str, int]]:
    out = []
    for item in text.split(","):
        arch, b = item.strip().split(":")
        out.append((arch, int(b)))
    return out


def free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def report_estimate(arch: str, batch_size: int, macs: int, params: int) -> dict:
    s = 6 * macs * batch_size / (REPORT_TFLOPS * 1e12)
    mem = (REPORT_ACT_ELEMENTS[arch] * 4 * batch_size + params * 12) / 1e9
    stated = REPORT_STATED.get(f"{arch}:{batch_size}", {})
    return {"s_per_batch_formula": s, "mem_gb_rule": mem,
            "s_per_batch_stated": stated.get("s_per_batch"), "mem_gb_stated": stated.get("mem_gb")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kompleksitas, waktu, dan memori")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--inference-archs", default=",".join(ARCHS))
    p.add_argument("--train-configs", default=DEFAULT_TRAIN)
    p.add_argument("--n-warmup", type=int, default=5)
    p.add_argument("--n-iter", type=int, default=30)
    p.add_argument("--inf-warmup", type=int, default=20)
    p.add_argument("--inf-iter", type=int, default=200)
    p.add_argument("--img-size", type=int, default=128, help="hanya diubah untuk tes CPU ringan")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--out")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True       # N-12
        torch.backends.cudnn.deterministic = False

    checks: list[dict] = []

    def add(name, expected, actual, ok, blocking=True):
        checks.append({"name": name, "expected": expected, "actual": actual, "ok": bool(ok), "blocking": blocking})

    static = {}
    for arch in ARCHS:
        set_seed(0)
        rep = complexity_report(build_model(arch, 10))
        rep["final_feature_map"] = rep["feature_shapes"][3][1:]
        static[arch] = rep
        for k, v in EXPECTED_STATIC[arch].items():
            add(f"{arch} {k}", v, rep[k], rep[k] == v)
    add("resnext50_32x4d peta akhir", [2048, 4, 4], static["resnext50_32x4d"]["final_feature_map"],
        static["resnext50_32x4d"]["final_feature_map"] == [2048, 4, 4])

    inference = {}
    for arch in [s for s in a.inference_archs.split(",") if s]:
        set_seed(0)
        model = build_model(arch, 10).to(device)
        r = measure_inference(model, device, a.inf_warmup, a.inf_iter, (1, 3, a.img_size, a.img_size))
        inference[arch] = r
        add(f"inferensi {arch} ms per gambar (rata-rata)", "berhingga dan positif", round(r["ms_per_image_mean"], 4),
            math.isfinite(r["ms_per_image_mean"]) and r["ms_per_image_mean"] > 0)
        del model
        free(device)

    train = []
    for arch, b in parse_configs(a.train_configs):
        set_seed(0)
        model = build_model(arch, 10)
        params = count_params(model)
        entry = {"arch": arch, "batch_size": b, "oom": False}
        try:
            entry.update(measure_train_step(model, b, device, a.n_warmup, a.n_iter, a.lr, a.img_size))
        except torch.cuda.OutOfMemoryError as e:
            entry.update({"oom": True, "error": str(e).splitlines()[0]})
        macs = static[arch]["macs_total"]
        entry["report"] = report_estimate(arch, b, macs, params)
        if not entry["oom"]:
            tflops = 6 * macs * b / entry["s_per_batch"] / 1e12
            entry["effective_tflops"] = tflops
            entry["utilization_of_peak"] = tflops / T4_PEAK_TFLOPS
            entry["s_per_batch_ratio_to_formula"] = entry["s_per_batch"] / entry["report"]["s_per_batch_formula"]
            if entry["peak_mem_gb"] is not None:
                entry["peak_steady_ratio_to_rule"] = entry["peak_steady_gb"] / entry["report"]["mem_gb_rule"]
        train.append(entry)
        base = arch == "resnext50_32x4d" and b == 64
        if entry["oom"]:
            add(f"langkah latih {arch} B = {b} tanpa OOM", "tanpa OOM", "OOM", False, blocking=base)
        else:
            add(f"langkah latih {arch} B = {b}: semua loss berhingga", 0, entry["nonfinite_steps"],
                entry["nonfinite_steps"] == 0)
            add(f"detik per batch {arch} B = {b}", f"rumus Laporan {entry['report']['s_per_batch_formula']:.4f}",
                round(entry["s_per_batch"], 4), True, blocking=False)
            if entry["peak_mem_gb"] is not None:
                add(f"memori puncak stabil {arch} B = {b} (GB)", f"aturan Laporan {entry['report']['mem_gb_rule']:.3f}",
                    round(entry["peak_steady_gb"], 3), True, blocking=False)
        del model
        free(device)

    report = {
        "ok": all(c["ok"] for c in checks if c["blocking"]),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "gpu_total_mem_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if device.type == "cuda" else None,
        **{k: v for k, v in static["resnext50_32x4d"].items()},
        "models": static,
        "inference": inference,
        "train_step": train,
        "report_ref": {"t4_peak_tflops": T4_PEAK_TFLOPS, "report_tflops": REPORT_TFLOPS,
                       "report_act_elements": REPORT_ACT_ELEMENTS, "report_stated": REPORT_STATED},
        "settings": {"n_warmup": a.n_warmup, "n_iter": a.n_iter, "inf_warmup": a.inf_warmup,
                     "inf_iter": a.inf_iter, "img_size": a.img_size, "lr": a.lr},
        "checks": checks,
    }
    for c in checks:
        status = "LULUS" if c["ok"] and c["blocking"] else ("CATAT" if not c["blocking"] else "GAGAL")
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    for e in train:
        if e["oom"]:
            print(f"{e['arch']} B = {e['batch_size']}: OOM")
            continue
        mem = "" if e["peak_mem_gb"] is None else (
            f", memori langkah pertama {e['peak_first_gb']:.2f} GB, stabil {e['peak_steady_gb']:.2f} GB, "
            f"aktivasi {e['activation_gb']:.2f} GB")
        print(f"{e['arch']} B = {e['batch_size']}: {e['s_per_batch']:.4f} detik per batch, "
              f"{e['effective_tflops']:.2f} TFLOPS efektif{mem}")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
