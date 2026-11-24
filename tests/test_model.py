"""Tes modul rxnet.model dan penghitung kompleksitas (RENCANA_IMPLEMENTASI Tahap 2).

Angka acuan berasal dari Laporan Tabel 6.2, Subbab 6.4, 6.6, dan Lampiran A rencana.
Penghitung Python murni di bawah (tanpa PyTorch) menjadi pembanding independen terhadap penghitung berbasis hook.
"""

import math

import pytest
import torch
from torch import nn

from rxnet.evaluation import complexity_report, count_macs, count_params, feature_shapes, params_by_part, receptive_field
from rxnet.model import ResNeXt, ResNeXtBlock, build_model, init_weights, resnext26_32x4d, resnext50_32x4d

PARAMS_R50_BY_PART = {"stem": 9536, "tahap1": 205824, "tahap2": 1197056, "tahap3": 7022592,
                      "tahap4": 14544896, "fc": 20490}
PARAMS_R50 = 23_000_394
PARAMS_R50_1000 = 25_028_904
PARAMS_R26 = 13_360_970
MACS_R50 = 1_380_732_928
MACS_R50_1000_224 = 4_230_479_872
MACS_R26 = 806_113_280
MACS_STRIDE_IN_1X1 = 1_229_737_984
RF_R50, RF_STRIDE_IN_1X1, RF_R26 = 427, 483, 195


# ---------- penghitung Python murni (Lampiran A.1, A.2, A.5) ----------

def reference_counts(layers, num_classes=10, img=128, stride_in_3x3=True, card=32, base=128):
    """Kembalikan (params, macs, rf) dari rumus. Konv tanpa bias, BN 2 x kanal, FC in x out + out."""
    params = macs = 0
    h = img

    def conv(c_in, c_out, k, s, g, h_in):
        nonlocal params, macs
        h_out = (h_in + 2 * (k // 2) - k) // s + 1
        params += c_out * (c_in // g) * k * k + 2 * c_out
        macs += h_out * h_out * c_out * (c_in // g) * k * k
        return h_out

    rf, jump = 1, 1
    h = conv(3, 64, 7, 2, 1, h)
    rf, jump = rf + 6 * jump, jump * 2
    h = (h + 2 - 3) // 2 + 1
    rf, jump = rf + 2 * jump, jump * 2
    c_in = 64
    for k, n in enumerate(layers):
        b, c_out = base * 2 ** k, base * 2 ** k * 2
        for i in range(n):
            s = 2 if (i == 0 and k > 0) else 1
            s1, s3 = (1, s) if stride_in_3x3 else (s, 1)
            h_mid = conv(c_in, b, 1, s1, 1, h)
            rf, jump = rf, jump * s1
            h_mid = conv(b, b, 3, s3, card, h_mid)
            rf, jump = rf + 2 * jump, jump * s3
            conv(b, c_out, 1, 1, 1, h_mid)
            if s != 1 or c_in != c_out:
                conv(c_in, c_out, 1, s, 1, h)
            h, c_in = h_mid, c_out
    params += c_in * num_classes + num_classes
    macs += c_in * num_classes
    return params, macs, rf


def test_reference_calculator_matches_report():
    assert reference_counts((3, 4, 6, 3)) == (PARAMS_R50, MACS_R50, RF_R50)
    assert reference_counts((3, 4, 6, 3), 1000, 224)[:2] == (PARAMS_R50_1000, MACS_R50_1000_224)
    assert reference_counts((2, 2, 2, 2)) == (PARAMS_R26, MACS_R26, RF_R26)
    assert reference_counts((3, 4, 6, 3), stride_in_3x3=False) == (PARAMS_R50, MACS_STRIDE_IN_1X1, RF_STRIDE_IN_1X1)


# ---------- model ----------

@pytest.fixture(scope="module")
def r50():
    torch.manual_seed(0)
    return resnext50_32x4d(10)


def test_param_count_and_parts(r50):
    assert count_params(r50) == PARAMS_R50
    assert count_params(r50, trainable_only=False) == PARAMS_R50
    assert params_by_part(r50) == PARAMS_R50_BY_PART


def test_param_count_variants():
    assert count_params(resnext50_32x4d(1000)) == PARAMS_R50_1000
    assert count_params(resnext26_32x4d(10)) == PARAMS_R26
    assert count_params(build_model("resnext26_32x4d")) == PARAMS_R26
    with pytest.raises(ValueError):
        build_model("resnet50")


def test_stage_and_logit_shapes(r50):
    shapes = feature_shapes(r50, (2, 3, 128, 128))
    assert shapes == [(2, 256, 32, 32), (2, 512, 16, 16), (2, 1024, 8, 8), (2, 2048, 4, 4), (2, 10)]
    with torch.no_grad():
        r50.eval()
        x = torch.randn(2, 3, 128, 128)
        assert r50.forward_features(x).shape == (2, 2048, 4, 4)
        assert r50.stem(x).shape == (2, 64, 32, 32)
        logits = r50(x)
    r50.train()
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()


def test_macs(r50):
    m = count_macs(r50)
    assert m["total"] == MACS_R50 and m["convention"] == "conv+linear"
    assert m["by_part"] == {"stem": 38_535_168, "tahap1": 207_093_760, "tahap2": 354_418_688,
                            "tahap3": 498_073_600, "tahap4": 282_591_232, "fc": 20_480}
    assert count_macs(resnext50_32x4d(1000), (1, 3, 224, 224))["total"] == MACS_R50_1000_224
    assert count_macs(resnext26_32x4d(10))["total"] == MACS_R26


def test_receptive_field(r50):
    assert receptive_field(r50) == RF_R50
    assert receptive_field(resnext26_32x4d(10)) == RF_R26


class StrideIn1x1Block(ResNeXtBlock):
    """Varian salah tafsir: stride dipindah ke konv 1x1 pertama. Jumlah parameter tetap sama."""

    def __init__(self, in_ch, width, out_ch, stride=1, cardinality=32, use_skip=True):
        super().__init__(in_ch, width, out_ch, stride, cardinality, use_skip)
        self.conv1.stride, self.conv2.stride = (stride, stride), (1, 1)


def test_stride_placement_detected_by_macs_and_rf(monkeypatch):
    import rxnet.model.resnext as rx
    monkeypatch.setattr(rx, "ResNeXtBlock", StrideIn1x1Block)
    wrong = rx.resnext50_32x4d(10)
    assert count_params(wrong) == PARAMS_R50
    assert feature_shapes(wrong)[3] == (1, 2048, 4, 4)
    assert count_macs(wrong)["total"] == MACS_STRIDE_IN_1X1
    assert receptive_field(wrong) == RF_STRIDE_IN_1X1


def test_grouped_conv_and_projections(r50):
    widths = (128, 256, 512, 1024)
    n_proj = 0
    for k, stage in enumerate(r50.stages):
        b = widths[k]
        for i, blk in enumerate(stage):
            assert blk.conv2.groups == 32
            assert tuple(blk.conv2.weight.shape) == (b, b // 32, 3, 3)
            assert blk.conv2.stride == ((2, 2) if (i == 0 and k > 0) else (1, 1))
            assert blk.conv1.stride == (1, 1) and blk.conv3.stride == (1, 1)
            if i == 0:
                assert blk.shortcut is not None
                n_proj += 1
            else:
                assert blk.shortcut is None
    assert n_proj == 4


def test_bias_and_layer_counts(r50):
    convs = [m for m in r50.modules() if isinstance(m, nn.Conv2d)]
    bns = [m for m in r50.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(convs) == 53 and len(bns) == 53
    assert all(c.bias is None for c in convs)
    assert r50.fc.bias is not None and tuple(r50.fc.weight.shape) == (10, 2048)
    assert sum(b.num_features for b in bns) == 34_112  # Lampiran A.3: buffer BN 2 x 34.112 + 53


def test_canonical_state_dict_keys(r50):
    sd = r50.state_dict()
    assert tuple(sd["stem.conv.weight"].shape) == (64, 3, 7, 7)
    for k, (n, b, c_in0) in enumerate(zip((3, 4, 6, 3), (128, 256, 512, 1024), (64, 256, 512, 1024))):
        c_out = 2 * b
        for i in range(n):
            c_in = c_in0 if i == 0 else c_out
            p = f"stages.{k}.{i}."
            assert tuple(sd[p + "conv1.weight"].shape) == (b, c_in, 1, 1)
            assert tuple(sd[p + "conv2.weight"].shape) == (b, b // 32, 3, 3)
            assert tuple(sd[p + "conv3.weight"].shape) == (c_out, b, 1, 1)
            for bn in ("bn1", "bn2", "bn3"):
                for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    assert p + f"{bn}.{suffix}" in sd
        assert tuple(sd[f"stages.{k}.0.shortcut.conv.weight"].shape) == (c_out, c_in0, 1, 1)
        assert f"stages.{k}.0.shortcut.bn.running_var" in sd
    assert tuple(sd["fc.weight"].shape) == (10, 2048) and tuple(sd["fc.bias"].shape) == (10,)
    prefixes = ("stem.conv.", "stem.bn.", "stages.", "fc.")
    assert all(key.startswith(prefixes) for key in sd)


def test_kaiming_fan_out_init(r50):
    checked, small = 0, []
    for name, m in r50.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        w = m.weight.detach()
        fan_out = w.shape[0] * w.shape[2] * w.shape[3]
        expected = math.sqrt(2.0 / fan_out)
        if w.numel() > 10_000:
            assert abs(w.std().item() - expected) / expected < 0.05, name
            checked += 1
        else:
            small.append((name, w.numel(), w.std().item() / expected))
    # Konv dengan bobot <= 10.000: stem 9.408, conv1 blok pertama tahap 1 8.192, tiga conv2 tahap 1 4.608.
    assert checked == 48
    assert sorted(n for _, n, _ in small) == [4608, 4608, 4608, 8192, 9408]
    assert all(0.9 < ratio < 1.1 for _, _, ratio in small)


def test_bn_and_fc_init(r50):
    for m in r50.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert torch.all(m.weight == 1) and torch.all(m.bias == 0)
    bound = 1 / math.sqrt(2048)  # bawaan nn.Linear: U(-1/sqrt(in), 1/sqrt(in))
    assert r50.fc.weight.abs().max().item() <= bound and r50.fc.bias.abs().max().item() <= bound


def test_init_is_seed_deterministic():
    torch.manual_seed(0)
    a = resnext26_32x4d(10).state_dict()
    torch.manual_seed(0)
    b = resnext26_32x4d(10).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    torch.manual_seed(1)
    c = resnext26_32x4d(10).state_dict()
    assert not torch.equal(a["stem.conv.weight"], c["stem.conv.weight"])


def test_init_weights_reapplies():
    m = resnext26_32x4d(10)
    with torch.no_grad():
        m.stages[0][0].bn1.weight.fill_(3.0)
    init_weights(m)
    assert torch.all(m.stages[0][0].bn1.weight == 1)


def test_backward_gives_finite_grads():
    torch.manual_seed(0)
    m = resnext26_32x4d(10)
    x, y = torch.randn(4, 3, 128, 128), torch.tensor([0, 3, 5, 9])
    loss = nn.functional.cross_entropy(m(x), y)
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_use_skip_flag():
    blk = ResNeXtBlock(256, 128, 256)
    assert blk.use_skip and blk.shortcut is None
    no_skip = ResNeXt((3, 4, 6, 3), use_skip=False)
    assert all(blk.shortcut is None and not blk.use_skip for s in no_skip.stages for blk in s)
    # tanpa skip, keempat proyeksi hilang: 4 x (C_in x C_out + 2 x C_out)
    proj = sum(ci * co + 2 * co for ci, co in ((64, 256), (256, 512), (512, 1024), (1024, 2048)))
    assert count_params(no_skip) == PARAMS_R50 - proj
    with torch.no_grad():
        assert no_skip.eval()(torch.randn(1, 3, 128, 128)).shape == (1, 10)


def test_block_rejects_bad_width():
    with pytest.raises(ValueError):
        ResNeXtBlock(64, 100, 256)


def test_complexity_report_keys(r50):
    rep = complexity_report(r50)
    assert rep["params_total"] == PARAMS_R50 and rep["macs_total"] == MACS_R50
    assert rep["feature_shapes"][3] == [1, 2048, 4, 4] and rep["receptive_field"] == RF_R50


def test_model_package_does_not_import_torchvision():
    import ast
    from pathlib import Path

    import rxnet.model as pkg
    for path in Path(pkg.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(name.startswith("torchvision") for name in names), path.name
