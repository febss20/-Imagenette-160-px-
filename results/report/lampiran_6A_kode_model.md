# Lampiran 6.A Kode Definisi Model

Kode di bawah disalin apa adanya dari repo implementasi acuan.

### `src/rxnet/model/blocks.py`

sha256 isi berkas (akhir baris LF) `76c4aca6d509941c12d4bf7789f697c28998f89a18ee9ff6bd268218da1bbd2b`

```python
"""Blok ResNeXt sesuai Laporan Algoritma 6.1 dan Gambar 6.1 (c) (RENCANA_IMPLEMENTASI 4.3, MOD-02, MOD-03).

Urutan di jalur utama: konv 1x1 ke b, BN, ReLU, konv 3x3 berkelompok (groups = cardinality, stride s),
BN, ReLU, konv 1x1 ke C_out, BN. Hasilnya dijumlahkan dengan skip lalu ReLU.
Stride diletakkan di konv 3x3 (MOD-05). Semua konvolusi tanpa bias karena diikuti BN.
"""

from __future__ import annotations

from collections import OrderedDict

from torch import Tensor, nn


def conv_bn(in_ch: int, out_ch: int, kernel: int, stride: int = 1, groups: int = 1) -> tuple[nn.Conv2d, nn.BatchNorm2d]:
    """Pasangan konvolusi tanpa bias dan BN. Padding = kernel // 2 (N-01)."""
    conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, groups=groups, bias=False)
    return conv, nn.BatchNorm2d(out_ch)


class ResNeXtBlock(nn.Module):
    """Satu blok ResNeXt berkelompok.

    in_ch  : kanal masukan C_in
    width  : lebar bottleneck b (kanal konv 3x3), harus habis dibagi cardinality
    out_ch : kanal keluaran C_out
    stride : stride konv 3x3
    use_skip : penanda skip (MOD-14). Bila False, blok tidak memiliki jalur skip maupun proyeksi.
    """

    def __init__(self, in_ch: int, width: int, out_ch: int, stride: int = 1,
                 cardinality: int = 32, use_skip: bool = True):
        super().__init__()
        if width % cardinality != 0:
            raise ValueError(f"width {width} tidak habis dibagi cardinality {cardinality}")
        self.in_ch, self.width, self.out_ch = in_ch, width, out_ch
        self.stride, self.cardinality, self.use_skip = stride, cardinality, use_skip

        self.conv1, self.bn1 = conv_bn(in_ch, width, 1)
        self.conv2, self.bn2 = conv_bn(width, width, 3, stride=stride, groups=cardinality)
        self.conv3, self.bn3 = conv_bn(width, out_ch, 1)
        self.relu = nn.ReLU(inplace=True)

        # Proyeksi 1x1 + BN bila s != 1 atau C_in != C_out (MOD-03).
        if use_skip and (stride != 1 or in_ch != out_ch):
            conv, bn = conv_bn(in_ch, out_ch, 1, stride=stride)
            self.shortcut = nn.Sequential(OrderedDict(conv=conv, bn=bn))
        else:
            self.shortcut = None

    def forward(self, x: Tensor) -> Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.use_skip:
            out = out + (x if self.shortcut is None else self.shortcut(x))
        return self.relu(out)
```

### `src/rxnet/model/resnext.py`

sha256 isi berkas (akhir baris LF) `73d9ae85f176f14c2941643630c618d4002806f7efa1073998e3de3c68a8c219`

```python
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
```

### `src/rxnet/model/init.py`

sha256 isi berkas (akhir baris LF) `536f86ce8429e42dd1eabb083688f50689f2b9d2f6fd7db7ce31f5ae0bce7aa6`

```python
"""Inisialisasi bobot (RENCANA_IMPLEMENTASI MOD-07 dan N-02).

- Konvolusi: Kaiming normal, mode fan_out, nonlinearity relu.
- BN: gamma = 1, beta = 0. Tidak ada inisialisasi gamma nol pada BN terakhir blok.
- FC: bawaan PyTorch (tidak diubah).
"""

from __future__ import annotations

from torch import nn


def init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
```
