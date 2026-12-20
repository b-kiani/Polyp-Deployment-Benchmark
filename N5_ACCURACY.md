# N5 | Segmentation accuracy of the final checkpoints

We evaluated 72 epoch-50 checkpoints. Each row combines three development partitions and three initialisations. The six main models share a comparison protocol. Only LR-ASPP MobileNetV3 used an ImageNet-pretrained backbone, so architecture alone cannot explain differences. The paired U-Net control and the seventh benchmark, nnU-Net 2D, appear separately.

Kvasir-SEG contributes 197 held-out images in 194 candidate groups after excluding ordinals 138, 395 and 719. FAR-POLYP-SEG contributes 432 positive images in 186 linked groups and 7,662 Healthy images in 444 linked groups. The audit excluded 87 occurrences of repeated frames. **FAR results are exploratory** because the pilot used this centre. The grouping evidence does not establish patient independence.

Brackets show descriptive 95% bootstrap intervals. We averaged images equally within each fit and the nine fits equally. The 2,000 paired draws (seed 2027) resampled partitions and initialisations independently, crossed them, and resampled whole groups within each cohort. Shared training data and only three levels of each training factor limit inference.

## Main finding

All six models had lower mean Dice on FAR positives than on the Kvasir-SEG holdout, despite the same ranking in both cohorts. LR-ASPP MobileNetV3 ranked first in both. Its mean Dice fell by 0.2033, from 0.8578 to 0.6545. The two datasets differ in case mix and image acquisition, so this difference cannot isolate a cause.

**False positives remained frequent.** LR-ASPP had the lowest rate among the six models. It predicted some foreground on 60.69% of FAR Healthy frames and a connected region of at least 100 pixels on 58.42%, averaged over the nine fits. For frames from folders containing only Healthy images, these rates were 60.28% and 58.03%. Neither overlap on positive images nor timing alone establishes clinical suitability.

## Six main models

### Kvasir-SEG

| Model | Dice | IoU | Empty (%) | Dice rank | Top draws (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR-ASPP MobileNetV3 | 0.8578 [0.8356, 0.8793] | 0.7787 [0.7525, 0.8052] | 0.06 [0.00, 0.44] | 1.00 [1.00, 1.00] | 100.00 |
| PraNet | 0.8234 [0.7962, 0.8490] | 0.7421 [0.7115, 0.7721] | 0.79 [0.00, 2.03] | 2.00 [2.00, 2.00] | 0.00 |
| U-Net | 0.7779 [0.7431, 0.8077] | 0.6863 [0.6504, 0.7194] | 1.52 [0.34, 3.28] | 3.00 [3.00, 3.00] | 0.00 |
| UNeXt | 0.7421 [0.7075, 0.7732] | 0.6468 [0.6111, 0.6802] | 1.58 [0.33, 3.18] | 4.00 [4.00, 4.00] | 0.00 |
| UltraLight VM-UNet | 0.6903 [0.6569, 0.7250] | 0.5764 [0.5421, 0.6126] | 0.00 [0.00, 0.00] | 5.00 [5.00, 5.00] | 0.00 |
| EGE-UNet | 0.6316 [0.5931, 0.6697] | 0.5214 [0.4848, 0.5591] | 0.00 [0.00, 0.00] | 6.00 [6.00, 6.00] | 0.00 |

### FAR positives

| Model | Dice | IoU | Empty (%) | Dice rank | Top draws (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR-ASPP MobileNetV3 | 0.6545 [0.6089, 0.6954] | 0.5601 [0.5162, 0.5988] | 3.96 [2.16, 5.98] | 1.00 [1.00, 1.00] | 99.95 |
| PraNet | 0.5545 [0.5110, 0.5966] | 0.4711 [0.4295, 0.5116] | 5.76 [2.53, 9.44] | 2.00 [2.00, 2.00] | 0.05 |
| U-Net | 0.4839 [0.4440, 0.5250] | 0.3964 [0.3599, 0.4344] | 7.90 [3.98, 12.40] | 3.00 [3.00, 4.00] | 0.00 |
| UNeXt | 0.4676 [0.4288, 0.5047] | 0.3804 [0.3439, 0.4155] | 8.77 [6.41, 11.55] | 4.00 [3.00, 4.00] | 0.00 |
| UltraLight VM-UNet | 0.3980 [0.3598, 0.4382] | 0.3036 [0.2699, 0.3402] | 0.03 [0.00, 0.19] | 5.00 [5.00, 6.00] | 0.00 |
| EGE-UNet | 0.3788 [0.3403, 0.4170] | 0.2930 [0.2594, 0.3277] | 0.62 [0.00, 1.40] | 6.00 [5.00, 6.00] | 0.00 |

We ranked mean Dice using midranks and divided top credit equally across ties. Empty predictions on positive images score zero for Dice and IoU.

### Contour accuracy on nonempty predictions

Each estimate pools the nonempty image–fit pairs shown. BF measures boundary F-score within two native pixels. HD95 is the mean of the pairwise 95th percentiles of bidirectional contour distance. Frequent empty predictions can make conditional contour scores appear favourable.

| Model | Cohort | Pairs | BF | HD95 (px) |
| --- | ---: | ---: | ---: | ---: |
| U-Net | Kvasir-SEG | 1,746/1,773 | 0.3508 [0.3268, 0.3759] | 98.49 [84.64, 112.45] |
| U-Net | FAR positives | 3,581/3,888 | 0.1866 [0.1657, 0.2089] | 168.91 [147.80, 189.54] |
| LR-ASPP MobileNetV3 | Kvasir-SEG | 1,772/1,773 | 0.3094 [0.2913, 0.3286] | 65.18 [54.16, 76.20] |
| LR-ASPP MobileNetV3 | FAR positives | 3,734/3,888 | 0.2119 [0.1928, 0.2340] | 99.03 [83.15, 115.77] |
| UNeXt | Kvasir-SEG | 1,745/1,773 | 0.2838 [0.2625, 0.3072] | 102.87 [90.95, 115.24] |
| UNeXt | FAR positives | 3,547/3,888 | 0.1668 [0.1479, 0.1863] | 156.23 [139.81, 173.70] |
| EGE-UNet | Kvasir-SEG | 1,773/1,773 | 0.1191 [0.1064, 0.1324] | 122.83 [107.62, 137.33] |
| EGE-UNet | FAR positives | 3,864/3,888 | 0.0698 [0.0605, 0.0798] | 172.61 [152.68, 191.66] |
| PraNet | Kvasir-SEG | 1,759/1,773 | 0.3419 [0.3202, 0.3636] | 74.53 [62.75, 86.07] |
| PraNet | FAR positives | 3,664/3,888 | 0.1933 [0.1731, 0.2157] | 130.09 [109.54, 152.36] |
| UltraLight VM-UNet | Kvasir-SEG | 1,773/1,773 | 0.1436 [0.1298, 0.1591] | 115.85 [102.35, 129.43] |
| UltraLight VM-UNet | FAR positives | 3,887/3,888 | 0.0788 [0.0665, 0.0922] | 195.54 [182.11, 210.37] |

### False positives on FAR Healthy frames

Any FP counts frames with any foreground. FP100 requires at least one eight-connected region of 100 or more native pixels. Area gives the mean percentage of pixels classified as foreground. Frame-level rates cannot estimate alarms per procedure.

| Model | Any FP (%) | FP100 (%) | Area (%) |
| --- | ---: | ---: | ---: |
| U-Net | 64.64 [54.58, 74.28] | 61.13 [51.02, 70.69] | 4.4987 [2.6892, 6.5883] |
| LR-ASPP MobileNetV3 | 60.69 [52.92, 66.57] | 58.42 [50.94, 64.07] | 4.0917 [2.7166, 6.2718] |
| UNeXt | 70.37 [63.27, 75.54] | 67.34 [59.95, 73.06] | 4.8634 [3.4232, 6.4749] |
| EGE-UNet | 97.65 [95.66, 99.12] | 97.08 [94.66, 98.84] | 7.4562 [4.8632, 10.4158] |
| PraNet | 70.84 [59.33, 82.84] | 69.42 [57.57, 81.73] | 12.0042 [7.4627, 17.0882] |
| UltraLight VM-UNet | 99.69 [99.19, 99.95] | 99.50 [98.69, 99.91] | 9.1127 [7.0468, 11.5372] |

### Rank stability

The top model differed between cohorts in one of 2,000 paired bootstrap draws. Kendall’s τ-b was 1.0000 [0.8667, 1.0000] (two-sided exact p = 0.00278 across 720 permutations).

| Model | FAR minus Kvasir Dice | τ-b omitting this model |
| --- | ---: | ---: |
| U-Net | -0.2940 [-0.3453, -0.2405] | 1.0000 |
| LR-ASPP MobileNetV3 | -0.2033 [-0.2512, -0.1578] | 1.0000 |
| UNeXt | -0.2745 [-0.3234, -0.2251] | 1.0000 |
| EGE-UNet | -0.2528 [-0.3061, -0.2017] | 1.0000 |
| PraNet | -0.2689 [-0.3190, -0.2198] | 1.0000 |
| UltraLight VM-UNet | -0.2923 [-0.3405, -0.2425] | 1.0000 |

Mean rank agreement was 0.9704 [0.8294, 1.0000] across distinct internal pairs and 0.9111 [0.7481, 1.0000] across matched cross-cohort fits. The latter minus the former was -0.0593 [-0.2074, 0.0889]. The interval for internal agreement and that for its comparison with cross-cohort agreement each used 1,979 finite draws. The other 21 draws contained no distinct internal pair.

## Matched U-Net control

The wider search selected 0.00003 for U-Net and the restricted search selected 0.0003. The following scores use the restricted rate.

| Cohort | Dice | IoU | Empty (%) | Pairs | BF | HD95 (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kvasir-SEG | 0.7949 [0.7636, 0.8227] | 0.7043 [0.6710, 0.7355] | 1.18 [0.17, 2.78] | 1,752/1,773 | 0.3435 [0.3206, 0.3687] | 97.40 [84.65, 109.71] |
| FAR positives | 0.4847 [0.4397, 0.5282] | 0.3916 [0.3454, 0.4361] | 5.71 [2.19, 10.07] | 3,666/3,888 | 0.1703 [0.1436, 0.1973] | 186.82 [153.74, 215.55] |

| Cohort | Any FP (%) | FP100 (%) | Area (%) |
| --- | ---: | ---: | ---: |
| FAR Healthy | 71.09 [58.07, 81.66] | 66.85 [52.93, 78.46] | 6.6072 [3.9302, 9.2863] |

For each paired contrast we used a two-sided centred bootstrap test and adjusted across both cohorts by the Holm method.

| Cohort | Wide minus restricted Dice | Raw p | Holm p |
| --- | ---: | ---: | ---: |
| Kvasir-SEG | -0.0170 [-0.0388, 0.0015] | 0.09245 | 0.18491 |
| FAR positives | -0.0008 [-0.0313, 0.0275] | 0.96302 | 0.96302 |

## Seventh benchmark | nnU-Net 2D

This budget-limited 2D pipeline used its own planning, training and inference recipe. We excluded it from the six-model ranking and paired contrasts.

| Cohort | Dice | IoU | Empty (%) | Pairs | BF | HD95 (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kvasir-SEG | 0.8191 [0.7914, 0.8440] | 0.7312 [0.7004, 0.7612] | 0.11 [0.00, 0.50] | 1,771/1,773 | 0.2759 [0.2470, 0.3042] | 74.58 [63.61, 85.90] |
| FAR positives | 0.5667 [0.5259, 0.6052] | 0.4750 [0.4353, 0.5108] | 1.49 [0.17, 3.19] | 3,830/3,888 | 0.1525 [0.1294, 0.1723] | 134.64 [122.06, 147.70] |

| Cohort | Any FP (%) | FP100 (%) | Area (%) |
| --- | ---: | ---: | ---: |
| FAR Healthy | 87.92 [80.95, 96.50] | 85.11 [76.79, 94.55] | 8.2379 [6.6120, 9.8700] |

## Sensitivity analyses and source

The accompanying [accuracy table](n5_accuracy.csv) gives equal-group estimates and, for FAR, equal-folder estimates. It separates the 4,742 Healthy frames in negative-only folders from the 2,920 Healthy frames in folders originally containing positives. These subgroup means have no bootstrap interval. Signed variance components treat model as fixed and partition and initialisation as random. Negative estimates can arise from the method of moments. The three-way interaction includes residual error.

The CSV uses fractions for rates and area. The tables above use percentages where marked. Blank CSV cells and NA indicate unavailable or inapplicable quantities. Interval endpoints use finite draws only. The CSV records the number of valid draws.

The SHA-256 digest of the source n5_statistics.json is `13e5ba90dfbf810051779c5f9d316cb22d67b39a438d543440512b5531c14da3`.
