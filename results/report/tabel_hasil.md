# Tabel hasil implementasi acuan ResNeXt-50 (32×4d) pada Imagenette 160 px

Dibuat oleh `scripts/make_report.py` dari berkas di `results/`. Angka Laporan hanya muncul di kolom berlabel Laporan.

## Tabel 1. Hasil evaluasi akhir pada val/ (3.925 gambar, bobot epoch ke-30, lr* = 0,01)

| Run | Seed | Top-1 val/ | F1-macro val/ | Akurasi validasi internal epoch terakhir |
|---|---|---|---|---|
| r01 | 0 | 0,8000 (3.140/3.925) | 0,8005 | 0,8057 |
| r04 | 1 | 0,7878 (3.092/3.925) | 0,7876 | 0,7645 |
| r05 | 2 | 0,7954 (3.122/3.925) | 0,7960 | 0,8057 |
| **Rata-rata ± sd** |  | **0,7944 ± 0,0062** | **0,7947 ± 0,0066** | 0,7920 ± 0,0238 |

Catatan: sd adalah simpangan baku sampel dengan ddof = 1 (N-08). Jumlah benar = Top-1 × 3.925 [hitungan].
Sumber: `results/final_metrics.json: top1, f1_macro, val_internal_acc_last, run_ids, seeds, n_images`.

## Tabel 2. Metrik per kelas (3 seed)

| Kelas | F1 rata-rata 3 seed | Presisi dari jumlah 3 seed | Recall dari jumlah 3 seed | Jumlah label (3 seed) |
|---|---|---|---|---|
| n01440764 | 0,8631 | 0,8598 | 0,8665 | 1.161 |
| n02102040 | 0,8706 | 0,8669 | 0,8743 | 1.185 |
| n02979186 | 0,7883 | 0,7906 | 0,7862 | 1.071 |
| n03000684 | 0,6781 | 0,6564 | 0,7012 | 1.158 |
| n03028079 | 0,8062 | 0,7908 | 0,8223 | 1.227 |
| n03394916 | 0,7558 | 0,7441 | 0,7673 | 1.182 |
| n03417042 | 0,8085 | 0,7878 | 0,8303 | 1.167 |
| n03425413 | 0,7463 | 0,7837 | 0,7120 | 1.257 |
| n03445777 | 0,7947 | 0,8286 | 0,7636 | 1.197 |
| n03888257 | 0,8354 | 0,8471 | 0,8239 | 1.170 |

Catatan: Presisi = diagonal / jumlah kolom dan recall = diagonal / jumlah baris pada confusion matrix jumlah 3 seed, baris = label dan kolom = prediksi [hitungan]. Nama kelas adalah nama folder Imagenette karena Laporan tidak menyebut nama lain.
Sumber: `results/final_metrics.json: per_class_f1_mean, confusion_matrix_sum, class_names`.

## Tabel 3. Run pelatihan, versi terukur dari Tabel 6.6 (lr* = 0,01)

| No | Run | Tahap | Epoch | Learning rate | Batch size | Seed | Status | Akurasi validasi internal epoch terakhir | Estimasi Laporan (menit) | Terukur (menit) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r01 | Pencarian LR (sekaligus ablasi LR) | 30 | 0,01 | 64 | 0 | selesai | 0,8057 (763/947) | 22,5 | 21,6 |
| 2 | r02 | Pencarian LR (sekaligus ablasi LR) | 30 | 0,05 | 64 | 0 | selesai | 0,7973 (755/947) | 22,5 | 21,7 |
| 3 | r03 | Pencarian LR (sekaligus ablasi LR) | 30 | 0,1 | 64 | 0 | selesai | 0,7360 (697/947) | 22,5 | 21,5 |
| 4 | r04 | Pelatihan akhir | 30 | 0,01 | 64 | 1 | selesai | 0,7645 (724/947) | 22,5 | 21,8 |
| 5 | r05 | Pelatihan akhir | 30 | 0,01 | 64 | 2 | selesai | 0,8057 (763/947) | 22,5 | 21,8 |
| 6 | r06 | Ablasi epoch | 15 | 0,01 | 64 | 0 | selesai | 0,7265 (688/947) | 11,3 | 10,8 |
| 7 | r07 | Ablasi epoch | 50 | 0,01 | 64 | 0 | selesai | 0,8458 (801/947) | 37,5 | 36,4 |
| 8 | r08 | Ablasi batch size | 30 | 0,01 | 32 | 0 | selesai | 0,8110 (768/947) | 22,5 | 22,0 |
| 9 | r09 | Ablasi batch size | 30 | 0,01 | 128 | 0 | selesai | 0,7518 (712/947) | 22,5 | 21,9 |
|  |  | **Total** | **275** |  |  |  |  |  | **206,3** | **199,5** |

Catatan: Terukur = rata-rata t_epoch_s × epoch / 60, tanpa waktu simpan checkpoint, sama dengan definisi waktu per epoch Tabel 6.8 (N-11) [hitungan]. Validasi internal berisi 947 gambar.
Sumber: `results/runs/<run_id>/run_summary.json: epochs_done, lr, batch_size, seed, status, final.val_acc, time.mean_t_epoch_s`, `Tabel 6.6 Laporan untuk kolom estimasi`.

## Tabel 4. Kompleksitas model, versi terukur dari Tabel 6.7 (Tesla T4, FP32)

| Ukuran | Laporan (estimasi) | Terukur |
|---|---|---|
| Parameter | 23,00 juta (23.000.394) | 23.000.394 |
| MACs (input 1×3×128×128) | 1,39 GMACs (skala dari paper [1]), 1,38 G hitungan langsung | 1,38 GMACs (1.380.732.928, konvensi conv+linear) |
| Memori GPU saat training (batch 64) | sekitar 3,8 GB | 2,79 GB puncak stabil, 7,60 GB puncak langkah pertama |
| Waktu per epoch | sekitar 0,75 menit | 0,725 menit (43,51 detik, rata-rata 3 seed) |
| Total 3 run × 30 epoch (r01, r04, r05) | 1,13 jam | 1,09 jam |
| Waktu inferensi per gambar (batch 1, tambahan PRT-05) | tidak diestimasi di Laporan | 6,99 ms rata-rata, 6,62 ms median (20 pemanasan, 200 iterasi) |

Catatan: Puncak stabil diukur sesudah 5 langkah pemanasan. Puncak langkah pertama memuat percobaan cudnn.benchmark.
Catatan: Total 3 run = jumlah rata-rata t_epoch_s × epoch / 3600 untuk tiga seed akhir [hitungan]. Laporan tidak menyebut tiga run yang mana (TEMUAN-08).
Catatan: GMACs terukur memakai hitungan langsung, sedangkan Laporan memakai 1,39 hasil skala (TEMUAN-01).
Sumber: `results/complexity.json: params_total, macs_total, macs_convention, train_step (resnext50_32x4d B = 64), inference.resnext50_32x4d`, `results/final_metrics.json: mean_t_epoch_s, run_ids`, `results/runs/<run_id>/run_summary.json: time.mean_t_epoch_s, epochs_done untuk total 3 run`.

## Tabel 5. Waktu dan memori model dasar dan model cadangan, versi terukur dari Tabel 6.8 (Tesla T4, FP32, B = 64)

| Varian | Parameter (juta) | GMACs | Detik per batch | Validasi (detik) | Menit per epoch | Memori (GB) |
|---|---|---|---|---|---|---|
| Dasar 32×4d, Laporan | 23,00 | 1,39 | 0,33 | 1,6 | 0,75 | 3,8 |
| Dasar 32×4d, terukur | 23,00 | 1,38 | 0,263 | 2,40 | 0,740 | 2,79 |
| ResNeXt-26 (cadangan), Laporan | 13,36 | 0,81 | 0,19 | 0,9 | 0,44 | 2,4 |
| ResNeXt-26 (cadangan), terukur | 13,36 | 0,81 | 0,162 | 2,54 | 0,433 | 1,89 |

Catatan: Detik per batch diukur dengan input acak yang sudah di GPU, sedangkan menit per epoch berasal dari satu epoch penuh dengan loader asli di Tahap 4 dan tidak memuat waktu simpan checkpoint (N-11).
Catatan: Memori adalah puncak stabil sesudah pemanasan. Menit per epoch = t_epoch_s / 60 [hitungan].
Sumber: `results/complexity.json: models.<arch>.params_total, models.<arch>.macs_total, train_step (B = 64): s_per_batch, peak_steady_gb`, `results/sanity_full_epoch_colab.json: epochs (B = 64): t_val_s, t_epoch_s`.

## Tabel 6. Hasil ablasi hyperparameter (titik dasar r01, akurasi validasi internal epoch terakhir)

| Faktor | Nilai | Run | Akurasi validasi internal | Loss validasi internal | Akurasi latih | Selisih terhadap dasar | Rasio terhadap sd | Bermakna | Rata-rata t_epoch_s | Memori puncak epoch 2+ (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Learning rate | 0,01 | r01 (dasar) | 0,8057 (763/947) | 0,5865 | 0,8035 |  |  |  | 43,21 | 2.791 |
| Learning rate | 0,05 | r02 | 0,7973 (755/947) | 0,6404 | 0,7731 | −8 gambar | −0,36 | tidak | 43,44 | 2.617 |
| Learning rate | 0,1 | r03 | 0,7360 (697/947) | 0,8183 | 0,6814 | −66 gambar | −2,93 | ya | 42,94 | 2.791 |
| Epoch | 15 | r06 | 0,7265 (688/947) | 0,8544 | 0,7028 | −75 gambar | −3,33 | ya | 43,04 | 2.791 |
| Epoch | 30 | r01 (dasar) | 0,8057 (763/947) | 0,5865 | 0,8035 |  |  |  | 43,21 | 2.791 |
| Epoch | 50 | r07 | 0,8458 (801/947) | 0,6481 | 0,8645 | +38 gambar | +1,69 | tidak | 43,63 | 2.564 |
| Batch size | 32 | r08 | 0,8110 (768/947) | 0,5920 | 0,8092 | +5 gambar | +0,22 | tidak | 43,93 | 1.407 |
| Batch size | 64 | r01 (dasar) | 0,8057 (763/947) | 0,5865 | 0,8035 |  |  |  | 43,21 | 2.791 |
| Batch size | 128 | r09 | 0,7518 (712/947) | 0,7634 | 0,7621 | −51 gambar | −2,26 | ya | 43,85 | 5.319 |

Catatan: Bermakna bila |selisih| > 2 × sd = 2 × 0,023777 = 0,0476, atau sekitar 45 gambar (ABL-09, TEMUAN-07) [hitungan]. sd adalah sd akurasi validasi internal 3 run dasar.
Catatan: Urutan nilai menurut akurasi (C4): learning rate 0,01 > 0,05 > 0,1, epoch 50 > 30 > 15, batch size 32 > 64 > 128.
Catatan: Memori puncak epoch 1 memuat percobaan cudnn.benchmark dan tidak dipakai di tabel ini.
Sumber: `results/ablation.json: rows, reading (diff_correct, ratio_to_sd, bermakna, sd, k), base_run_id`, `results/ablation.csv berisi baris yang sama`.
