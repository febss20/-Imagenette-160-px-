# Imagenette 160 px dengan ResNeXt-50 (32×4d), implementasi acuan

Implementasi acuan (benchmark) Tugas Besar Deep Learning Kelompok 6. Model ditulis dari awal di PyTorch tanpa model jadi dari torchvision. Rencana lengkap ada di `docs/RENCANA_IMPLEMENTASI.md` (folder `docs` tidak dilacak git).

## Lokasi eksekusi

| Tempat | Dipakai untuk |
|---|---|
| Laptop | menulis kode, `pytest` di CPU, fixture CPU |
| GitHub privat, branch `plan/uas` | satu-satunya sumber kode |
| Colab versi browser, GPU T4 | uji kewarasan GPU, pengukuran komputasi, 9 run, evaluasi akhir |
| Google Drive `MyDrive/imagenette_rx/` | arsip dataset, checkpoint, bobot, log, hasil |

## Laptop

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\check_repo.py --repo .
```

## Colab

1. Di Colab Secrets, buat `GITHUB_TOKEN` berisi token fine-grained read-only untuk repo ini, lalu aktifkan Notebook access.
2. File > Open notebook > GitHub, centang "Include private repos", pilih repo ini, branch `plan/uas`, lalu buka `notebooks/00_setup.ipynb`.
3. Runtime > Change runtime type > T4 GPU, lalu jalankan semua sel.
4. Salin `env.json` dan `data_check.json` dari `MyDrive/imagenette_rx/results/` ke folder `results/` di laptop.

## Struktur

| Folder | Isi | Peran |
|---|---|---|
| `src/rxnet/data` | pipeline data | Anggota 2 |
| `src/rxnet/model` | ResNeXt | Anggota 1 |
| `src/rxnet/train`, `src/rxnet/ablation` | pelatihan dan ablasi | Anggota 3 |
| `src/rxnet/evaluation` | metrik dan komputasi | Anggota 4 |
| `src/rxnet/report`, `notebooks/` | tabel, gambar, integrasi | Anggota 5 |
| `scripts/` | titik masuk baris perintah | |
| `tests/` | pytest CPU | |
| `bench/` | fixture dan laporan pembanding anggota | |
| `members/` | kode anggota yang dibandingkan | |
| `results/` | hasil kecil (JSON dan CSV) | |
