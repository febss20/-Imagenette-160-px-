"""ResNeXt sesuai Laporan Algoritma 6.2 dan Tabel 6.2 (RENCANA_IMPLEMENTASI 4.3, MOD-01 sampai MOD-08).

Susunan untuk input 3x128x128:
    stem   : konv 7x7 s2 p3, BN, ReLU, max pool 3x3 s2 p1   -> 64x32x32
    tahap 1: blok x n1, b = 128,  keluaran 256,  stride 1    -> 256x32x32
    tahap 2: blok x n2, b = 256,  keluaran 512,  stride 2    -> 512x16x16
    tahap 3: blok x n3, b = 512,  keluaran 1024, stride 2    -> 1024x8x8
    tahap 4: blok x n4, b = 1024, keluaran 2048, stride 2    -> 2048x4x4
    kepala : global average pooling, FC 2048 -> num_classes
Stride hanya ada di blok pertama setiap tahap. Lebar dan kanal keluaran dua kali lipat setiap tahap.
"""

from __future__ import annotations

from torch import Tensor, nn

from .blocks import ResNeXtBlock, conv_bn
from .init import init_weights

STEM_CHANNELS = 64
EXPANSION = 2  # C_out = 2 x b pada Tabel 6.2 (128 -> 256, ..., 1024 -> 2048)


class Stem(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = STEM_CHANNELS):
        super().__init__()
        self.conv, self.bn = conv_bn(in_ch, out_ch, 7, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class ResNeXt(nn.Module):
    def __init__(self, layers: tuple[int, ...] = (3, 4, 6, 3), num_classes: int = 10,
                 cardinality: int = 32, base_width: int = 128, use_skip: bool = True):
        super().__init__()
        self.layers = tuple(layers)
        self.num_classes, self.cardinality = num_classes, cardinality
        self.base_width, self.use_skip = base_width, use_skip

        self.stem = Stem()
        stages = []
        in_ch = STEM_CHANNELS
        for k, n_blocks in enumerate(self.layers):
            width = base_width * 2 ** k
            out_ch = width * EXPANSION
            stride = 1 if k == 0 else 2
            blocks = []
            for i in range(n_blocks):
                blocks.append(ResNeXtBlock(in_ch, width, out_ch, stride=stride if i == 0 else 1,
                                           cardinality=cardinality, use_skip=use_skip))
                in_ch = out_ch
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.num_features = in_ch
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, num_classes)
        init_weights(self)

    def stage_outputs(self, x: Tensor) -> list[Tensor]:
        """Keluaran keempat tahap, dipakai untuk uji bentuk MOD-08."""
        outs = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs

    def forward_features(self, x: Tensor) -> Tensor:
        """Peta fitur akhir [B, 2048, H/32, W/32]."""
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self.forward_features(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def resnext50_32x4d(num_classes: int = 10) -> ResNeXt:
    return ResNeXt((3, 4, 6, 3), num_classes=num_classes)


def resnext26_32x4d(num_classes: int = 10) -> ResNeXt:
    return ResNeXt((2, 2, 2, 2), num_classes=num_classes)


ARCHS = {"resnext50_32x4d": resnext50_32x4d, "resnext26_32x4d": resnext26_32x4d}


def build_model(arch: str, num_classes: int = 10) -> ResNeXt:
    """Membuat model dari nama arsitektur di config (kunci "arch" pada 4.8.2)."""
    if arch not in ARCHS:
        raise ValueError(f"arsitektur tidak dikenal: {arch}. Pilihan: {sorted(ARCHS)}")
    return ARCHS[arch](num_classes)
