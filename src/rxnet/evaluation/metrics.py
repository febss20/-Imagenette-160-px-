"""Metrik klasifikasi dan agregasi seed (RENCANA_IMPLEMENTASI 4.5, PRT-05, N-08, N-09).

- Top-1 = jumlah prediksi benar / jumlah gambar.
- Confusion matrix 10×10 dengan baris = label sebenarnya dan kolom = prediksi.
- F1 per kelas = 2PR / (P + R). Bila P + R = 0, F1 kelas itu 0 (sama dengan zero_division=0 di scikit-learn).
  F1-macro = rata-rata F1 per kelas tanpa bobot.
- Simpangan baku seed memakai simpangan baku sampel (ddof = 1, N-08).
Ditulis tanpa scikit-learn supaya anggota bisa membandingkan rumus apa adanya (A11).
"""

from __future__ import annotations

import math


def confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int = 10) -> list[list[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("panjang y_true dan y_pred berbeda")
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if not (0 <= t < num_classes and 0 <= p < num_classes):
            raise ValueError(f"label di luar 0..{num_classes - 1}: {t}, {p}")
        cm[t][p] += 1
    return cm


def compute_metrics(y_true: list[int], y_pred: list[int], num_classes: int = 10) -> dict:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true kosong")
    per_class = {}
    f1s = []
    for c in range(num_classes):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(num_classes))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(c)] = {"precision": precision, "recall": recall, "f1": f1, "support": support,
                             "predicted": predicted, "tp": tp}
        f1s.append(f1)
    correct = sum(cm[c][c] for c in range(num_classes))
    return {"top1": correct / n, "f1_macro": sum(f1s) / num_classes, "n": n, "correct": correct,
            "per_class": per_class, "confusion_matrix": cm}


def aggregate_seeds(values: list[float], ddof: int = 1) -> dict:
    n = len(values)
    if n == 0:
        raise ValueError("values kosong")
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - ddof)) if n - ddof > 0 else None
    return {"values": list(values), "mean": mean, "sd": sd, "ddof": ddof, "n": n}


def sum_matrices(matrices: list[list[list[int]]]) -> list[list[int]]:
    """Jumlah confusion matrix beberapa seed (N-09)."""
    k = len(matrices[0])
    return [[sum(m[i][j] for m in matrices) for j in range(k)] for i in range(k)]
