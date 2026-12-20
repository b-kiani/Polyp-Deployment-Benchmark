# Day 1 | Batch-one software timing

Each row summarises 1,000 measurements per mode across ten matched blocks of 100 validation frames. The software pipeline starts with an encoded frame in memory and ends with an overlay on the host. Times are in milliseconds. On-time frames took at most 33.3 ms.

The primary analysis uses FP32. nnU-Net is supplementary and uses its own preprocessing and inference. CUDA runs of nnU-Net use mixed precision. CPU runs disable autocast. The fused selective scan required by UltraLight VM-UNet is unavailable on CPU.

The values describe a single session per target. The study requires two calibration days, a frozen choice and a third day for assessment. These measurements exclude the camera and display.

## Day-one findings

Four of the six primary models met the 33.3 ms pipeline p95 deadline on the T4. UNeXt had the lowest p95 at 17.88 ms. PraNet averaged 19.00 ms for inference alone, while its pipeline p95 was 33.82 ms. At the deadline boundary, the within-session intervals for both PraNet and UltraLight VM-UNet spanned 33.3 ms.

No tested CPU configuration met the pipeline deadline. LR-ASPP MobileNetV3 came closest with two threads, at 48.02 ms p95. Its inference mean of 29.78 ms would have passed an inference-only screen. These CPU results describe the assigned host and thread settings. They do not determine feasibility on other hardware.

Each model used the epoch-50 checkpoint from partition 1 and seed 2027. Timing used only validation frames. The accuracy tables average nine fits per model. We report the two analyses separately and will use only development scores for model choice.

## Main models

| Target | Model | Mean inference | Pipeline p50 | Pipeline p95 | Pipeline p99 | On time |
|---|---|---:|---:|---:|---:|---:|
| Tesla T4 | UNeXt | 4.37 | 13.28 | 17.88 | 37.34 | 96.8% |
| Tesla T4 | LR-ASPP MobileNetV3 | 6.04 | 14.80 | 20.19 | 38.69 | 96.5% |
| Tesla T4 | EGE-UNet | 13.94 | 22.54 | 29.56 | 45.65 | 95.6% |
| Tesla T4 | UltraLight VM-UNet | 17.08 | 25.97 | 31.20 | 50.79 | 95.4% |
| Tesla T4 | PraNet | 19.00 | 27.33 | 33.82 | 50.95 | 94.8% |
| Tesla T4 | U-Net | 63.52 | 68.89 | 73.78 | 89.90 | 0.0% |
| CPU × 1 | LR-ASPP MobileNetV3 | 39.67 | 51.34 | 57.80 | 81.50 | 0.0% |
| CPU × 1 | EGE-UNet | 44.51 | 55.94 | 63.12 | 86.70 | 0.0% |
| CPU × 1 | UNeXt | 63.69 | 75.32 | 84.19 | 104.68 | 0.0% |
| CPU × 1 | PraNet | 351.90 | 362.13 | 385.24 | 394.12 | 0.0% |
| CPU × 1 | U-Net | 1961.06 | 1977.94 | 2027.52 | 2048.26 | 0.0% |
| CPU × 2 | LR-ASPP MobileNetV3 | 29.78 | 41.16 | 48.02 | 69.25 | 0.0% |
| CPU × 2 | EGE-UNet | 36.56 | 47.85 | 57.75 | 75.47 | 0.0% |
| CPU × 2 | UNeXt | 39.93 | 51.20 | 65.98 | 79.90 | 0.0% |
| CPU × 2 | PraNet | 228.67 | 237.54 | 263.01 | 283.39 | 0.0% |
| CPU × 2 | U-Net | 1020.45 | 1034.59 | 1075.69 | 1095.42 | 0.0% |
| CPU × 4 | LR-ASPP MobileNetV3 | 30.93 | 44.81 | 58.21 | 75.39 | 0.0% |
| CPU × 4 | UNeXt | 38.63 | 52.69 | 70.29 | 83.67 | 0.0% |
| CPU × 4 | EGE-UNet | 41.06 | 54.71 | 71.90 | 85.75 | 0.0% |
| CPU × 4 | PraNet | 226.77 | 238.35 | 268.59 | 355.67 | 0.0% |
| CPU × 4 | U-Net | 958.38 | 972.66 | 1036.99 | 1066.60 | 0.0% |

## Supplementary nnU-Net

| Target | Model | Mean inference | Pipeline p50 | Pipeline p95 | Pipeline p99 | On time |
|---|---|---:|---:|---:|---:|---:|
| Tesla T4 | nnU-Net 2D | 17.66 | 31.62 | 37.49 | 58.06 | 88.2% |
| CPU × 1 | nnU-Net 2D | 748.61 | 760.86 | 794.77 | 817.68 | 0.0% |
| CPU × 2 | nnU-Net 2D | 408.22 | 418.28 | 452.23 | 469.79 | 0.0% |
| CPU × 4 | nnU-Net 2D | 373.81 | 389.10 | 423.05 | 485.90 | 0.0% |

## Within-session uncertainty

The intervals below use 2,000 paired bootstrap draws of whole timing blocks, with the same draws across primary models on each target. The bounds are descriptive 2.5th and 97.5th percentiles in milliseconds. They do not include variation across days or hosts.

| Target | Model | Mean inference interval | Pipeline p95 interval |
|---|---|---:|---:|
| Tesla T4 | UNeXt | 4.28 to 4.46 | 16.96 to 18.61 |
| Tesla T4 | LR-ASPP MobileNetV3 | 5.93 to 6.17 | 18.94 to 20.50 |
| Tesla T4 | EGE-UNet | 13.80 to 14.09 | 26.59 to 32.24 |
| Tesla T4 | UltraLight VM-UNet | 16.87 to 17.31 | 30.00 to 35.07 |
| Tesla T4 | PraNet | 18.69 to 19.34 | 31.78 to 36.58 |
| Tesla T4 | U-Net | 62.60 to 64.39 | 73.19 to 73.99 |
| CPU × 1 | LR-ASPP MobileNetV3 | 39.45 to 39.89 | 57.01 to 58.45 |
| CPU × 1 | EGE-UNet | 44.29 to 44.76 | 61.81 to 65.73 |
| CPU × 1 | UNeXt | 63.32 to 64.12 | 82.42 to 88.26 |
| CPU × 1 | PraNet | 351.41 to 352.52 | 384.25 to 386.51 |
| CPU × 1 | U-Net | 1958.92 to 1963.21 | 2021.76 to 2031.66 |
| CPU × 2 | LR-ASPP MobileNetV3 | 29.45 to 30.12 | 46.52 to 53.00 |
| CPU × 2 | EGE-UNet | 36.28 to 36.79 | 53.85 to 60.82 |
| CPU × 2 | UNeXt | 39.64 to 40.28 | 59.08 to 71.20 |
| CPU × 2 | PraNet | 227.20 to 230.49 | 260.22 to 265.57 |
| CPU × 2 | U-Net | 1017.39 to 1023.82 | 1073.22 to 1079.17 |
| CPU × 4 | LR-ASPP MobileNetV3 | 30.49 to 31.45 | 53.18 to 68.38 |
| CPU × 4 | UNeXt | 38.19 to 39.10 | 59.96 to 76.94 |
| CPU × 4 | EGE-UNet | 40.65 to 41.52 | 61.42 to 77.30 |
| CPU × 4 | PraNet | 225.13 to 228.72 | 262.21 to 272.34 |
| CPU × 4 | U-Net | 956.77 to 960.41 | 1034.04 to 1040.25 |

## Session details

| Target | Group | Host CPU | PyTorch | Start UTC | End UTC |
|---|---|---|---|---|---|
| Tesla T4 | primary | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.10.0+cu130 | 2026-12-19T18:31:52 | 2026-12-19T18:37:14 |
| Tesla T4 | supplement | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.11.0+cu130 | 2026-12-19T18:37:23 | 2026-12-19T18:38:18 |
| CPU × 1 | primary | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T18:05:36 | 2026-12-19T19:32:57 |
| CPU × 2 | primary | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T19:33:17 | 2026-12-19T20:21:52 |
| CPU × 4 | primary | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T20:22:11 | 2026-12-19T21:09:02 |
| CPU × 1 | supplement | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T21:09:22 | 2026-12-19T21:35:42 |
| CPU × 2 | supplement | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T21:35:56 | 2026-12-19T21:50:26 |
| CPU × 4 | supplement | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | 2026-12-19T21:50:39 | 2026-12-19T22:04:03 |

The [complete table](n5_timing_day1.csv) includes both modes and memory measurements. GPU peaks include resident models. Process memory is the peak across the full session.
