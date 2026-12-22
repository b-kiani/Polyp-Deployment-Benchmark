# N5 | Three-day software timing and model selection

We compared two rules for a 33.3 ms frame deadline. Rule A required the 95th percentile of software pipeline time to meet the deadline on both calibration days. Rule B required mean inference time to meet it on both days. Each rule selected the eligible model with the highest development Dice for partition 1 and seed 2027. We froze the choices before day three.

## Performance on day three

| Rule | Successes | Misses | Abstentions | Success rate |
|---|---:|---:|---:|---:|
| A | 1/4 | 0 | 3 | 25.0% |
| B | 1/4 | 2 | 1 | 25.0% |

The paired difference in success rates (A minus B) was **+0.0 percentage points**. Each of the 4 target settings carried equal weight. The three CPU settings use different thread counts and share a host within each day.

A success requires the chosen model to achieve a day-three pipeline p95 of at most 33.3 ms. A miss means the chosen model exceeded the deadline. An abstention means no model qualified on both calibration days. A target is infeasible on day three if all supported models missed the pipeline deadline. Infeasibility can coincide with a miss or an abstention.

| Target | Rule | Frozen choice | Outcome | Day 3 p95 (ms) | Infeasible | Sustained choice |
|---|---|---|---|---:|---|---|
| Tesla T4 | A | LR-ASPP MobileNetV3 | success | 18.72 | No | Yes |
| Tesla T4 | B | LR-ASPP MobileNetV3 | success | 18.72 | No | Yes |
| CPU × 1 | A | — | abstention | — | Yes | — |
| CPU × 1 | B | — | abstention | — | Yes | — |
| CPU × 2 | A | — | abstention | — | Yes | — |
| CPU × 2 | B | LR-ASPP MobileNetV3 | miss | 46.79 | Yes | No |
| CPU × 4 | A | — | abstention | — | Yes | — |
| CPU × 4 | B | LR-ASPP MobileNetV3 | miss | 66.63 | Yes | No |

The [decision table](n5_decisions.csv) includes both timing measures for each choice. A dash indicates that no choice was made.

## Pipeline time by model

Sustained performance requires the pipeline p95 to meet the deadline on every day and across all 3,000 measurements pooled for each model and target. We used the unrounded values for all decisions. The last percentage counts day-three frames that met the deadline.

The T4 supports all six main models in FP32. The CPU runs omit UltraLight VM-UNet because its fused selective scan requires CUDA. nnU-Net uses a separate pipeline and is a supplementary benchmark outside both selection rules.

### Tesla T4

| Model | Day 1 p95 (ms) | Day 2 p95 (ms) | Day 3 p95 (ms) | Pooled p95 (ms) | Sustained | Day 3 on time |
|---|---:|---:|---:|---:|---|---:|
| U-Net | 73.78 | 73.41 | 73.16 | 73.51 | No | 0.0% |
| LR-ASPP MobileNetV3 | 20.19 | 19.15 | 18.72 | 19.20 | Yes | 97.0% |
| UNeXt | 17.88 | 17.13 | 17.14 | 17.30 | Yes | 97.0% |
| EGE-UNet | 29.56 | 26.07 | 26.79 | 27.40 | Yes | 95.8% |
| PraNet | 33.82 | 35.04 | 31.48 | 33.81 | No | 95.2% |
| UltraLight VM-UNet | 31.20 | 31.43 | 29.67 | 30.95 | Yes | 95.5% |

### CPU × 1

| Model | Day 1 p95 (ms) | Day 2 p95 (ms) | Day 3 p95 (ms) | Pooled p95 (ms) | Sustained | Day 3 on time |
|---|---:|---:|---:|---:|---|---:|
| U-Net | 2027.52 | 1573.53 | 1959.82 | 2017.09 | No | 0.0% |
| LR-ASPP MobileNetV3 | 57.80 | 54.57 | 56.38 | 56.85 | No | 0.0% |
| UNeXt | 84.19 | 74.92 | 132.62 | 100.60 | No | 0.0% |
| EGE-UNet | 63.12 | 59.34 | 83.15 | 78.08 | No | 0.0% |
| PraNet | 385.24 | 339.94 | 346.38 | 369.69 | No | 0.0% |

### CPU × 2

| Model | Day 1 p95 (ms) | Day 2 p95 (ms) | Day 3 p95 (ms) | Pooled p95 (ms) | Sustained | Day 3 on time |
|---|---:|---:|---:|---:|---|---:|
| U-Net | 1075.69 | 827.65 | 869.38 | 1056.72 | No | 0.0% |
| LR-ASPP MobileNetV3 | 48.02 | 45.87 | 46.79 | 47.10 | No | 0.0% |
| UNeXt | 65.98 | 56.30 | 64.23 | 64.09 | No | 0.0% |
| EGE-UNet | 57.75 | 55.63 | 58.49 | 58.08 | No | 0.0% |
| PraNet | 263.01 | 243.70 | 249.25 | 252.71 | No | 0.0% |

### CPU × 4

| Model | Day 1 p95 (ms) | Day 2 p95 (ms) | Day 3 p95 (ms) | Pooled p95 (ms) | Sustained | Day 3 on time |
|---|---:|---:|---:|---:|---|---:|
| U-Net | 1036.99 | 806.99 | 814.56 | 996.27 | No | 0.0% |
| LR-ASPP MobileNetV3 | 58.21 | 49.97 | 66.63 | 62.81 | No | 0.0% |
| UNeXt | 70.29 | 61.69 | 73.33 | 71.30 | No | 0.0% |
| EGE-UNet | 71.90 | 73.59 | 78.44 | 74.86 | No | 0.0% |
| PraNet | 268.59 | 235.25 | 293.69 | 269.74 | No | 0.0% |

The [full primary table](n5_timing_primary.csv) gives 1,000 observations per day, model, target and mode. It reports both modes, eligibility and descriptive 95% bootstrap intervals. We resampled matched blocks within each day and target (2,000 draws). The intervals do not capture variation between days or hosts.

## Computing environment

Times cover a single frame in PyTorch eager mode. Inference starts with a prepared tensor. The pipeline starts with an encoded frame in memory and ends with the overlay on the host. Camera, storage and display delays are outside this measurement. These observations describe the tested configurations only.

| Target | Day | UTC date | Host processor | PyTorch | GPU peak (MiB) | Process peak RSS (MiB) |
|---|---:|---|---|---|---:|---:|
| Tesla T4 | 1 | 2026-12-19 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.10.0+cu130 | 452.0 | 2474.1 |
| Tesla T4 | 2 | 2026-12-21 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.10.0+cu130 | 451.9 | 2699.3 |
| Tesla T4 | 3 | 2026-12-22 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.10.0+cu130 | 450.7 | 2826.8 |
| CPU × 1 | 1 | 2026-12-19 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1330.1 |
| CPU × 1 | 2 | 2026-12-21 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1322.3 |
| CPU × 1 | 3 | 2026-12-22 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1347.1 |
| CPU × 2 | 1 | 2026-12-19 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1309.7 |
| CPU × 2 | 2 | 2026-12-21 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1302.6 |
| CPU × 2 | 3 | 2026-12-22 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1338.8 |
| CPU × 4 | 1 | 2026-12-19 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1306.1 |
| CPU × 4 | 2 | 2026-12-21 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1299.4 |
| CPU × 4 | 3 | 2026-12-22 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.11.0+cpu | — | 1340.2 |

GPU memory includes resident models. Peak resident set size (RSS) covers the process. A dash denotes an unavailable measure.

[Evaluation protocol](N5_PROTOCOL.md) · [Frozen choices](choices.json)

SHA-256 of the archived choices file is `8211b7249f431a6e37edcbba0c5285c42d14faf79a7cf78a5a72cecbfef04561`.

## Supplementary nnU-Net 2D timing

The [separate nnU-Net table](n5_timing_nnunet.csv) reports the four targets on each of three days. The supplementary T4 runs used PyTorch 2.11.0+cu130 with automatic mixed precision (AMP). The primary T4 runs used 2.10.0+cu130 with FP32. CPU inference used PyTorch 2.11.0+cpu with FP32. Each row covers 1,000 measurements per mode. These results did not enter selection or the comparison of rules.

In both timing tables the GPU peak is the largest allocation measured during that model's blocks across both modes, including resident models and inputs. Process peak RSS covers the entire session and is shared by models in that session. Memory is in MiB. Pooled rows leave memory blank.
