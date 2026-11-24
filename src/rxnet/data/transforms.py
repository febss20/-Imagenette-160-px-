"""Transformasi latih dan eval (Laporan Subbab 6.5.1, Algoritma 6.3 baris 4 sampai 7, DAT-05, DAT-06).

Parameter yang tidak disebut Laporan memakai bawaan torchvision (KEPUTUSAN N-03) dan ditulis eksplisit.
"""

from __future__ import annotations

from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMG_SIZE = 128
RESIZE_EVAL = 146


def build_train_transform(img_size: int = IMG_SIZE) -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3),
                            interpolation=InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_eval_transform(img_size: int = IMG_SIZE, resize: int = RESIZE_EVAL) -> T.Compose:
    return T.Compose([
        T.Resize(resize, interpolation=InterpolationMode.BILINEAR),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
