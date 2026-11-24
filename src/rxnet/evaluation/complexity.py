"""Hitung parameter, MACs, bentuk peta fitur, dan bidang reseptif (RENCANA_IMPLEMENTASI 4.5, MOD-08 sampai MOD-13).

Konvensi MACs (Lampiran A.2): konvolusi = elemen keluaran x (C_in / groups) x kH x kW, FC = in x out.
Bias, BN, ReLU, pooling, dan penjumlahan skip tidak dihitung.

Pembagian per bagian memakai nama kunci kanonik 4.3: stem, stages.0 sampai stages.3, fc.
Model anggota dengan nama lain dipetakan lewat adapter.
"""

from __future__ import annotations

import torch
from torch import fx, nn

MACS_CONVENTION = "conv+linear"
PARTS = ("stem", "tahap1", "tahap2", "tahap3", "tahap4", "fc")


def part_of(name: str) -> str:
    """Nama bagian Tabel 6.2 untuk nama parameter atau modul kanonik."""
    head = name.split(".")
    if head[0] == "stem":
        return "stem"
    if head[0] == "stages":
        return f"tahap{int(head[1]) + 1}"
    if head[0] == "fc":
        return "fc"
    return "lainnya"


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def params_by_part(model: nn.Module) -> dict[str, int]:
    out = {k: 0 for k in PARTS}
    for name, p in model.named_parameters():
        key = part_of(name)
        out[key] = out.get(key, 0) + p.numel()
    return out


def _run_eval(model: nn.Module, x: torch.Tensor, fn=None):
    """Forward dalam mode eval tanpa gradien, lalu kembalikan mode semula."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return (fn or model)(x)
    finally:
        model.train(was_training)


def _device_of(model: nn.Module) -> torch.device:
    p = next(model.parameters(), None)
    return p.device if p is not None else torch.device("cpu")


def count_macs(model: nn.Module, input_shape=(1, 3, 128, 128)) -> dict:
    """MACs untuk satu forward dengan input_shape (batch 1 berarti MACs per gambar)."""
    by_part = {k: 0 for k in PARTS}
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            if isinstance(module, nn.Conv2d):
                k = module.kernel_size[0] * module.kernel_size[1]
                macs = output.numel() * (module.in_channels // module.groups) * k
            else:
                macs = output.numel() * module.in_features
            key = part_of(name)
            by_part[key] = by_part.get(key, 0) + macs
        return hook

    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(make_hook(name)))
    try:
        _run_eval(model, torch.zeros(input_shape, device=_device_of(model)))
    finally:
        for h in hooks:
            h.remove()
    return {"total": sum(by_part.values()), "by_part": by_part, "convention": MACS_CONVENTION,
            "input_shape": list(input_shape)}


def feature_shapes(model: nn.Module, input_shape=(1, 3, 128, 128)) -> list[tuple[int, ...]]:
    """Bentuk keluaran keempat tahap lalu bentuk logits, termasuk dimensi batch."""
    x = torch.zeros(input_shape, device=_device_of(model))
    stages = _run_eval(model, x, model.stage_outputs)
    logits = _run_eval(model, x)
    return [tuple(t.shape) for t in stages] + [tuple(logits.shape)]


def _pair(v) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else tuple(v)


def receptive_field(model: nn.Module) -> int:
    """Bidang reseptif teoretis peta fitur terdalam, dihitung analitik dari graf model.

    Graf diambil dengan torch.fx. Untuk setiap konvolusi dan pooling berjendela:
        r_out = r_in + (k_eff - 1) x j_in,  j_out = j_in x s,  k_eff = d x (k - 1) + 1
    Pada penjumlahan (skip) diambil r terbesar. Global pooling tidak dihitung.
    Hasilnya r terbesar di seluruh graf, yaitu bidang reseptif sebelum global pooling.
    """
    gm = fx.symbolic_trace(model)
    modules = dict(gm.named_modules())
    state: dict[fx.Node, tuple[int, int]] = {}
    best = 1

    for node in gm.graph.nodes:
        parents = [a for a in node.all_input_nodes if a in state]
        if node.op == "placeholder":
            state[node] = (1, 1)
            continue
        if not parents:
            continue
        r = max(state[p][0] for p in parents)
        j = state[parents[0]][1]
        if any(state[p][1] != j for p in parents):
            raise ValueError(f"jump berbeda pada simpul {node.name}")
        mod = modules.get(node.target) if node.op == "call_module" else None
        if isinstance(mod, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.Linear)):
            continue
        if isinstance(mod, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k, s = _pair(mod.kernel_size), _pair(mod.stride)
            d = _pair(getattr(mod, "dilation", 1))
            if k[0] != k[1] or s[0] != s[1] or d[0] != d[1]:
                raise ValueError(f"kernel tidak persegi pada {node.target}")
            r = r + (d[0] * (k[0] - 1)) * j
            j = j * s[0]
        state[node] = (r, j)
        best = max(best, r)
    return best


def complexity_report(model: nn.Module, input_shape=(1, 3, 128, 128)) -> dict:
    """Ringkasan statis untuk results/complexity.json (bagian waktu diisi di Tahap 4)."""
    macs = count_macs(model, input_shape)
    return {
        "params_total": count_params(model),
        "params_by_part": params_by_part(model),
        "macs_total": macs["total"],
        "macs_by_part": macs["by_part"],
        "macs_convention": macs["convention"],
        "input_shape": list(input_shape),
        "feature_shapes": [list(s) for s in feature_shapes(model, input_shape)],
        "receptive_field": receptive_field(model),
    }
