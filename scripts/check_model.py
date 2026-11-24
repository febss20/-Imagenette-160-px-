"""Cek semua kriteria Tahap 2 (RENCANA_IMPLEMENTASI Bagian 5, Tahap 2).

Pemakaian:
    python scripts/check_model.py --out results/model_check_tahap2.json
    python scripts/check_model.py --device cuda --out .../model_check_tahap2_colab.json   # di Colab

Penghitungan parameter, MACs, dan bidang reseptif selalu di CPU. Bila --device cuda, forward juga
dijalankan di GPU dan logits dibandingkan dengan CPU. Kode keluar 0 bila semua cek lulus, 1 bila ada yang gagal.
"""

from __future__ import annotations

import argparse
import math
import sys

import torch
from torch import nn

from rxnet.common.io import write_json
from rxnet.evaluation.complexity import complexity_report, count_macs, count_params, receptive_field
from rxnet.model import resnext26_32x4d, resnext50_32x4d

# Laporan Tabel 6.2, Subbab 6.4, 6.6, dan Lampiran A rencana.
EXPECTED = {
    "params_r50": 23_000_394,
    "params_by_part": {"stem": 9536, "tahap1": 205824, "tahap2": 1197056, "tahap3": 7022592,
                       "tahap4": 14544896, "fc": 20490},
    "params_r50_1000": 25_028_904,
    "params_r26": 13_360_970,
    "macs_r50": 1_380_732_928,
    "macs_r50_1000_224": 4_230_479_872,
    "macs_r26": 806_113_280,
    "rf_r50": 427,
    "feature_shapes": [[2, 256, 32, 32], [2, 512, 16, 16], [2, 1024, 8, 8], [2, 2048, 4, 4], [2, 10]],
}
KAIMING_MIN_WEIGHTS = 10_000   # KEPUTUSAN Tahap 2
KAIMING_REL_TOL = 0.05         # KEPUTUSAN Tahap 2
DEVICE_ABS_TOL = 1e-4          # USULAN Tahap 2, sama dengan toleransi B2


def run(device: str) -> dict:
    checks: list[dict] = []

    def add(name, expected, actual, ok=None):
        checks.append({"name": name, "expected": expected, "actual": actual,
                       "ok": (expected == actual) if ok is None else bool(ok)})

    torch.manual_seed(0)
    model = resnext50_32x4d(10)
    rep = complexity_report(model)
    add("parameter ResNeXt-50 10 kelas", EXPECTED["params_r50"], rep["params_total"])
    add("parameter per bagian Tabel 6.2", EXPECTED["params_by_part"], rep["params_by_part"])
    add("parameter ResNeXt-50 1.000 kelas", EXPECTED["params_r50_1000"], count_params(resnext50_32x4d(1000)))
    add("parameter ResNeXt-26 10 kelas", EXPECTED["params_r26"], count_params(resnext26_32x4d(10)))
    add("MACs ResNeXt-50 pada 1x3x128x128", EXPECTED["macs_r50"], rep["macs_total"])
    add("MACs 1.000 kelas pada 1x3x224x224", EXPECTED["macs_r50_1000_224"],
        count_macs(resnext50_32x4d(1000), (1, 3, 224, 224))["total"])
    add("MACs ResNeXt-26 pada 1x3x128x128", EXPECTED["macs_r26"], count_macs(resnext26_32x4d(10))["total"])
    add("bidang reseptif", EXPECTED["rf_r50"], receptive_field(model))

    groups_ok, n_proj, proj_pos_ok = True, 0, True
    for k, stage in enumerate(model.stages):
        for i, blk in enumerate(stage):
            b = blk.width
            groups_ok &= blk.conv2.groups == 32 and tuple(blk.conv2.weight.shape) == (b, b // 32, 3, 3)
            has_proj = blk.shortcut is not None
            n_proj += has_proj
            proj_pos_ok &= has_proj == (i == 0)
    add("konv 3x3 groups 32 dan bobot [b, b/32, 3, 3]", True, bool(groups_ok))
    add("jumlah proyeksi skip", 4, n_proj)
    add("proyeksi hanya di blok pertama tiap tahap", True, bool(proj_pos_ok))

    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    worst, n_checked = 0.0, 0
    for _, m in convs:
        w = m.weight.detach()
        if w.numel() > KAIMING_MIN_WEIGHTS:
            expected_std = math.sqrt(2.0 / (w.shape[0] * w.shape[2] * w.shape[3]))
            worst = max(worst, abs(w.std().item() - expected_std) / expected_std)
            n_checked += 1
    add("selisih relatif std Kaiming fan_out terbesar", f"< {KAIMING_REL_TOL}", round(worst, 5),
        ok=worst < KAIMING_REL_TOL)
    add("jumlah konv yang dicek Kaiming", 48, n_checked)
    add("jumlah lapisan konv dan BN", [53, 53],
        [len(convs), sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())])
    add("konv tanpa bias, FC dengan bias", True,
        all(m.bias is None for _, m in convs) and model.fc.bias is not None)

    model = model.to(device).eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 128, 128, generator=g)
    with torch.no_grad():
        stages = model.stage_outputs(x[:2].to(device))
        logits_dev = model(x.to(device)).cpu()
    shapes = [list(t.shape) for t in stages] + [list(logits_dev[:2].shape)]
    add(f"bentuk keluaran tahap dan logits di {device}", EXPECTED["feature_shapes"], shapes)
    add(f"logits berhingga di {device}", True, bool(torch.isfinite(logits_dev).all()))

    if device != "cpu":
        model_cpu = model.to("cpu")
        with torch.no_grad():
            logits_cpu = model_cpu(x)
        diff = (logits_dev - logits_cpu).abs().max().item()
        add(f"selisih logits {device} dan cpu", f"< {DEVICE_ABS_TOL}", diff, ok=diff < DEVICE_ABS_TOL)

    return {
        "ok": all(c["ok"] for c in checks),
        "device": device,
        "torch": torch.__version__,
        "complexity": rep,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cek kriteria Tahap 2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA tidak tersedia")
        return 1

    report = run(a.device)
    for c in report["checks"]:
        status = "LULUS" if c["ok"] else "GAGAL"
        print(f"[{status}] {c['name']}: harapan {c['expected']}, hasil {c['actual']}")
    if a.out:
        write_json(a.out, report)
        print(f"hasil ditulis ke {a.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
