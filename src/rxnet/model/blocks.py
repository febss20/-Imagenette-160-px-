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
