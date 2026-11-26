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

Dataset lokal untuk tes data asli dan fixture: ekstrak `imagenette2-160.tgz` ke `data/imagenette2-160` (diabaikan git).

```
.venv\Scripts\python scripts\check_data.py --data-root data\imagenette2-160 --out results\data_check_tahap1.json
.venv\Scripts\python scripts\check_model.py --out results\model_check_tahap2.json
.venv\Scripts\python scripts\make_fixtures.py --data-root data\imagenette2-160
```

Proyeksi waktu 9 run dari hasil epoch penuh Colab (Tahap 4), dengan anggaran menit GPU yang tersedia:

```
.venv\Scripts\python scripts\plan_decision.py --epoch-times results\sanity_full_epoch_colab.json --budget-min 240 --out results\plan_decision.json
```

`make_fixtures.py` menulis fixture ke `bench/fixtures/`. Berkas `.pt` tidak masuk git dan diunggah manual ke `MyDrive/imagenette_rx/fixtures/`. Yang di-commit hanya `MANIFEST.json` dan fixture JSON.

## Colab

1. Di Colab Secrets, buat `GITHUB_TOKEN` berisi token fine-grained read-only untuk repo ini, lalu aktifkan Notebook access.
2. File > Open notebook > GitHub, centang "Include private repos", pilih repo ini, branch `plan/uas`, lalu buka `notebooks/00_setup.ipynb`.
3. Runtime > Change runtime type > T4 GPU, lalu jalankan semua sel.
4. Salin `env.json` dan `data_check.json` dari `MyDrive/imagenette_rx/results/` ke folder `results/` di laptop.
5. Tahap 1 sampai 4 dijalankan lewat `notebooks/01_sanity.ipynb` dengan cara yang sama. Berkas JSON yang perlu disalin disebut di sel penutup setiap tahap.
6. Run resmi dijalankan lewat `notebooks/02_run.ipynb` dengan mengisi `RUN_IDS` per sesi. Bila sesi terputus, Run all lagi dan run lanjut dari checkpoint terakhir. Run ditolak bila working tree tidak bersih.
7. Seleksi lr* (Tahap 5), evaluasi akhir val/ dan ringkasan 3 seed (Tahap 6), serta ringkasan ablasi (Tahap 7) dijalankan lewat `notebooks/03_eval_report.ipynb`. Run all aman diulang: seleksi dan evaluasi yang sudah lulus tidak diulang, dan ringkasan ablasi tidak membaca val/.

Config run dibuat di laptop lalu di-commit sebelum dijalankan di Colab. Perintah pertama membuat r01 sampai r03. Perintah kedua dijalankan setelah `results/lr_selection.json` ada, dengan nilai `lr_star` dari berkas itu, untuk membuat r04 sampai r09:

```
.venv\Scripts\python scripts\make_run_configs.py
.venv\Scripts\python scripts\make_run_configs.py --lr-star <lr_star>
```

Setelah `results/runs/<run seed 0>/eval_val.json` disalin dari Drive (Tahap 6), fixture prediksi dan metrik dibuat di laptop lalu diunggah juga ke `MyDrive/imagenette_rx/fixtures/`:

```
.venv\Scripts\python scripts\make_fixtures.py --from-eval results\runs\r01\eval_val.json
```

Setelah `results/ablation.csv` dan folder `results/runs/r06` sampai `r09` disalin dari Drive (Tahap 7), tabel ablasi dibuat ulang di laptop untuk dibandingkan. Bobot tidak ada di laptop, jadi cek sha256 bobot dilewati:

```
.venv\Scripts\python scripts\summarize.py --ablation --runs-dir results\runs --lr-selection results\lr_selection.json --final-metrics results\final_metrics.json --val-access-log results\val_access_log.jsonl --out-csv <folder sementara>\ablation.csv --out <folder sementara>\ablation.json --no-check-weights
```

Tabel, gambar, dan lampiran untuk Laporan (Tahap 8) dibuat di laptop dari berkas di `results/` saja, tanpa GPU dan tanpa val/. Hasilnya ditulis ke `results/report/`:

```
.venv\Scripts\python scripts\make_report.py --results results --out results\report
```

## Uji prediksi gambar baru

Ketiga model akhir (r01, r04, r05) bisa dipakai untuk mengklasifikasi gambar baru. Hasilnya hanya demonstrasi, bukan angka resmi Laporan. Model hanya mengenal 10 kelas Imagenette, dan gambar dari folder `data/imagenette2-160` ditolak.

Laptop: salin `weights_final.pt` dari `MyDrive/imagenette_rx/runs/r01/`, `r04/`, dan `r05/` ke `weights\r01\`, `weights\r04\`, dan `weights\r05\`, taruh gambar uji di `uji_gambar\`, lalu:

```
.venv\Scripts\python scripts\predict.py uji_gambar --weights-dir weights --out uji_gambar\hasil.json
```

Folder `weights/` dan `uji_gambar/` diabaikan git. Colab: buka `notebooks/04_predict.ipynb`, Run all, lalu pilih gambar di sel unggah. GPU tidak wajib.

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
