"""Ringkasan model untuk Lampiran 6.B (RENCANA_IMPLEMENTASI Tahap 8, MOD-08 sampai MOD-13).

Satu baris per bagian: stem, setiap blok ResNeXt, average pooling, dan FC. Setiap baris memuat bentuk keluaran,
parameter (termasuk BN), dan MACs dengan konvensi konvolusi + FC (Lampiran A.2). Jumlah setiap kolom wajib sama
dengan count_params dan count_macs, jadi ringkasan ini tidak bisa diam-diam berbeda dari complexity.json.
"""

from __future__ import annotations

import torch
from torch import nn

from rxnet.evaluation.complexity import count_macs, count_params


def _describe(name: str, m: nn.Module) -> str:
    if name == "stem":
        return "konv 7×7/2 (64), BN, ReLU, max pool 3×3/2"
    if name == "avgpool":
        return "average pooling global"
    if name == "fc":
        return f"FC {m.in_features} → {m.out_features}"
    skip = "proyeksi 1×1" if getattr(m, "shortcut", None) is not None else "identitas"
    return (f"blok {m.in_ch} → {m.width} (g = {m.cardinality}) → {m.out_ch}, stride {m.stride}, skip {skip}")


def model_summary(model: nn.Module, input_shape=(1, 3, 128, 128)) -> dict:
    """Baris ringkasan dan total. ValueError bila total tidak sama dengan count_params dan count_macs."""
    rows_mod: list[tuple[str, nn.Module]] = [("stem", model.stem)]
    for k, stage in enumerate(model.stages):
        for i, block in enumerate(stage):
            rows_mod.append((f"stages.{k}.{i}", block))
    rows_mod += [("avgpool", model.avgpool), ("fc", model.fc)]

    shapes: dict[str, list[int]] = {}
    macs = {name: 0 for name, _ in rows_mod}
    hooks = []

    def shape_hook(name):
        def hook(module, inputs, output):
            shapes[name] = list(output.shape[1:])
        return hook

    def macs_hook(row):
        def hook(module, inputs, output):
            if isinstance(module, nn.Conv2d):
                k = module.kernel_size[0] * module.kernel_size[1]
                macs[row] += output.numel() * (module.in_channels // module.groups) * k
            else:
                macs[row] += output.numel() * module.in_features
        return hook

    names = {id(m): n for n, m in model.named_modules()}
    for row, m in rows_mod:
        hooks.append(m.register_forward_hook(shape_hook(row)))
        for sub in m.modules():
            if isinstance(sub, (nn.Conv2d, nn.Linear)):
                hooks.append(sub.register_forward_hook(macs_hook(row)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(input_shape))
    finally:
        model.train(was_training)
        for h in hooks:
            h.remove()

    rows = []
    for row, m in rows_mod:
        k = row.split(".")
        part = f"tahap{int(k[1]) + 1}" if k[0] == "stages" else row
        rows.append({"name": row, "module": names[id(m)], "part": part, "description": _describe(row, m),
                     "output_shape": shapes[row], "params": sum(p.numel() for p in m.parameters()),
                     "macs": macs[row]})
    total_params, total_macs = sum(r["params"] for r in rows), sum(r["macs"] for r in rows)
    ref_params, ref_macs = count_params(model), count_macs(model, input_shape)["total"]
    if total_params != ref_params or total_macs != ref_macs:
        raise ValueError(f"total ringkasan tidak cocok: parameter {total_params} vs {ref_params}, "
                         f"MACs {total_macs} vs {ref_macs}")
    return {"input_shape": list(input_shape), "rows": rows, "params_total": total_params, "macs_total": total_macs,
            "n_blocks": sum(1 for r in rows if r["name"].startswith("stages."))}


def summary_markdown(summary: dict, arch: str, fmt) -> str:
    """Tabel Lampiran 6.B. fmt adalah rxnet.report.tables.fmt."""
    lines = [f"Model `{arch}`, input {'×'.join(map(str, summary['input_shape']))}, MACs dengan konvensi "
             "konvolusi + FC (Lampiran A.2 rencana).", "",
             "| No | Bagian | Modul | Keterangan | Bentuk keluaran | Parameter | MACs |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(summary["rows"], 1):
        lines.append(f"| {i} | {r['part']} | `{r['module']}` | {r['description']} | "
                     f"{'×'.join(map(str, r['output_shape']))} | {fmt(r['params'], 0)} | {fmt(r['macs'], 0)} |")
    lines.append(f"| | **Total** | | {summary['n_blocks']} blok ResNeXt | | **{fmt(summary['params_total'], 0)}** | "
                 f"**{fmt(summary['macs_total'], 0)}** |")
    return "\n".join(lines)


def model_code_markdown(paths: list, root) -> str:
    """Isi Lampiran 6.A: kode definisi model apa adanya, satu blok kode per berkas beserta sha256-nya."""
    import hashlib
    from pathlib import Path
    parts = []
    for p in paths:
        p = Path(p)
        text = p.read_bytes().decode("utf-8").replace("\r\n", "\n")  # akhir baris LF di semua mesin
        rel = p.resolve().relative_to(Path(root).resolve()).as_posix()
        parts += [f"### `{rel}`", "", f"sha256 isi berkas (akhir baris LF) "
                  f"`{hashlib.sha256(text.encode('utf-8')).hexdigest()}`", "", "```python", text.rstrip("\n"), "```", ""]
    return "\n".join(parts)
