# Lampiran 6.B Ringkasan Model

Model `resnext50_32x4d`, input 1×3×128×128, MACs dengan konvensi konvolusi + FC (Lampiran A.2 rencana).

| No | Bagian | Modul | Keterangan | Bentuk keluaran | Parameter | MACs |
|---|---|---|---|---|---|---|
| 1 | stem | `stem` | konv 7×7/2 (64), BN, ReLU, max pool 3×3/2 | 64×32×32 | 9.536 | 38.535.168 |
| 2 | tahap1 | `stages.0.0` | blok 64 → 128 (g = 32) → 256, stride 1, skip proyeksi 1×1 | 256×32×32 | 63.488 | 63.438.848 |
| 3 | tahap1 | `stages.0.1` | blok 256 → 128 (g = 32) → 256, stride 1, skip identitas | 256×32×32 | 71.168 | 71.827.456 |
| 4 | tahap1 | `stages.0.2` | blok 256 → 128 (g = 32) → 256, stride 1, skip identitas | 256×32×32 | 71.168 | 71.827.456 |
| 5 | tahap2 | `stages.1.0` | blok 256 → 256 (g = 32) → 512, stride 2, skip proyeksi 1×1 | 512×16×16 | 349.184 | 138.936.320 |
| 6 | tahap2 | `stages.1.1` | blok 512 → 256 (g = 32) → 512, stride 1, skip identitas | 512×16×16 | 282.624 | 71.827.456 |
| 7 | tahap2 | `stages.1.2` | blok 512 → 256 (g = 32) → 512, stride 1, skip identitas | 512×16×16 | 282.624 | 71.827.456 |
| 8 | tahap2 | `stages.1.3` | blok 512 → 256 (g = 32) → 512, stride 1, skip identitas | 512×16×16 | 282.624 | 71.827.456 |
| 9 | tahap3 | `stages.2.0` | blok 512 → 512 (g = 32) → 1024, stride 2, skip proyeksi 1×1 | 1024×8×8 | 1.390.592 | 138.936.320 |
| 10 | tahap3 | `stages.2.1` | blok 1024 → 512 (g = 32) → 1024, stride 1, skip identitas | 1024×8×8 | 1.126.400 | 71.827.456 |
| 11 | tahap3 | `stages.2.2` | blok 1024 → 512 (g = 32) → 1024, stride 1, skip identitas | 1024×8×8 | 1.126.400 | 71.827.456 |
| 12 | tahap3 | `stages.2.3` | blok 1024 → 512 (g = 32) → 1024, stride 1, skip identitas | 1024×8×8 | 1.126.400 | 71.827.456 |
| 13 | tahap3 | `stages.2.4` | blok 1024 → 512 (g = 32) → 1024, stride 1, skip identitas | 1024×8×8 | 1.126.400 | 71.827.456 |
| 14 | tahap3 | `stages.2.5` | blok 1024 → 512 (g = 32) → 1024, stride 1, skip identitas | 1024×8×8 | 1.126.400 | 71.827.456 |
| 15 | tahap4 | `stages.3.0` | blok 1024 → 1024 (g = 32) → 2048, stride 2, skip proyeksi 1×1 | 2048×4×4 | 5.550.080 | 138.936.320 |
| 16 | tahap4 | `stages.3.1` | blok 2048 → 1024 (g = 32) → 2048, stride 1, skip identitas | 2048×4×4 | 4.497.408 | 71.827.456 |
| 17 | tahap4 | `stages.3.2` | blok 2048 → 1024 (g = 32) → 2048, stride 1, skip identitas | 2048×4×4 | 4.497.408 | 71.827.456 |
| 18 | avgpool | `avgpool` | average pooling global | 2048×1×1 | 0 | 0 |
| 19 | fc | `fc` | FC 2048 → 10 | 10 | 20.490 | 20.480 |
| | **Total** | | 16 blok ResNeXt | | **23.000.394** | **1.380.732.928** |

Sumber: `rxnet.report.model_summary` atas `rxnet.model.build_model`. Total parameter dan MACs sama dengan `results/complexity.json` (params_total, macs_total).
