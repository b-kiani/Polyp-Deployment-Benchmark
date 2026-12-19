# N3 results | Six polyp segmentation models

Six models completed 67 learning-rate trials on Kvasir-SEG. Only U-Net changed learning rate when the search range widened. All six selected rates were inside the final search range. U-Net averaged 0.6566 validation Dice with the wider grid and 0.5168 with the restricted grid. This difference is descriptive because the same validation images informed both choices.

Each FAR result uses one checkpoint frozen after five epochs with seed 2027. Kvasir Dice averages three seeds on the 100 validation images. The two columns differ in both cohort and seed coverage.

| Model | Wide LR | Restricted LR | Kvasir Dice | FAR Dice (95% CI) | FAR IoU | Normal frames with any prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 3e-05 | 0.0003 | 0.6566 | 0.347 (0.316–0.379) | 0.2573 | 91.02% |
| LR-ASPP MobileNetV3 | 0.0003 | 0.0003 | 0.8317 | 0.609 (0.570–0.647) | 0.5105 | 57.83% |
| UNeXt | 0.001 | 0.001 | 0.5867 | 0.315 (0.282–0.348) | 0.2271 | 96.68% |
| EGE-UNet | 0.001 | 0.001 | 0.5532 | 0.320 (0.290–0.352) | 0.2269 | 99.87% |
| PraNet | 0.0003 | 0.0003 | 0.6590 | 0.297 (0.259–0.335) | 0.2225 | 96.95% |
| UltraLight VM-UNet | 0.001 | 0.001 | 0.5538 | 0.310 (0.279–0.338) | 0.2210 | 99.78% |

FAR Dice and IoU are image means on **432 positive frames**. False-positive rates use **7,662 normal frames** after excluding all 87 occurrences of repeated frames.

**LR-ASPP MobileNetV3 had the highest observed FAR Dice and the lowest false-positive rate.** It still marked 4,431 of 7,662 normal frames (57.83%) as positive. Requiring a connected region of at least 100 pixels reduced this to 4,309 frames (56.24%). These frame counts cannot be interpreted as alarms per procedure.

Only LR-ASPP used an ImageNet-pretrained backbone, so this comparison cannot isolate the effect of architecture. This exploratory, single-centre, single-seed external analysis cannot establish clinical effectiveness or deployment speed.

## Reproduction notes

We published the [selection plan and FAR audit amendment](N3_PROTOCOL.md) during training, before external scoring, in commit `7449b664247da8be246f7389a3d3eff5899c81ad`. N3 used partition 1 only. No N2 checkpoint was reused. We excluded zero-based Kvasir ordinals 138, 395 and 719 from every role because an earlier smoke test had used them. Training preserved the 700 training and 100 validation images and left the 197 internal test images sealed. The overlap audit reused N0 fingerprints for the 197 test and three excluded images.

Each completed trial had 875 AdamW updates in FP32. Across all trials, 58,625 updates were recorded and 0 trials diverged. Measured worker time was 2.613 hours summed across both Tesla T4 GPUs. This includes setup within trials and validation. Times overlap between workers and exclude environment setup. They cannot establish inference speed or billable Kaggle time.

### Learning-rate stability

These are the final validation Dice scores on 100 images at the selected wide-grid rate. The sample SD describes three seeds on the same validation partition. The last column subtracts the selected restricted mean from the selected wide mean. Both used the same validation images that informed selection. A wider grid can yield a lower mean because only the two highest-scoring rates advance from each screen.

| Model | Trials | Extra rates (low/high) | Boundary | 2027 | 2028 | 2029 | SD | Restricted mean | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 15 | 1/0 | No | 0.6672 | 0.6435 | 0.6592 | 0.0121 | 0.5168 | +0.1399 |
| LR-ASPP MobileNetV3 | 10 | 0/0 | No | 0.8179 | 0.8448 | 0.8323 | 0.0134 | 0.8317 | +0.0000 |
| UNeXt | 10 | 0/0 | No | 0.6146 | 0.5729 | 0.5725 | 0.0242 | 0.5867 | +0.0000 |
| EGE-UNet | 10 | 0/0 | No | 0.5527 | 0.5515 | 0.5555 | 0.0021 | 0.5532 | +0.0000 |
| PraNet | 12 | 0/0 | No | 0.6289 | 0.6905 | 0.6576 | 0.0308 | 0.6590 | +0.0000 |
| UltraLight VM-UNet | 10 | 0/0 | No | 0.5425 | 0.5542 | 0.5646 | 0.0111 | 0.5538 | +0.0000 |

A boundary flag means the screening or confirmed optimum is still an outer endpoint. Treat that rate as provisional. The [trial records](n3_trials.json) give full-precision rates. Each curve entry gives epoch, cumulative updates, training loss, native validation Dice and native validation IoU. The [selection record](n3_freeze.json) gives both finalist pairs and the exact checkpoint checksums. A differing rate needs paired retraining before a held-out tuning benefit can be claimed.

### External sample and uncertainty

The [audit](far_audit.json) verified the archive and all 432 mask pairs. There were no exact Kvasir matches. Eight orientation-specific DCT candidates fell below the correlation threshold. Other forms of overlap remain possible. The first audit detected 38 repeated RGB groups within FAR, of which 37 spanned folders. All 87 occurrences were normal frames. Before scoring we excluded these from the primary analysis and retained them for sensitivity estimates.

Sixteen patient folders were involved. Linking them transitively yielded 444 resampling components from 455 folders. The positive sample covers 187 folders in 186 components. The retained controls cover 454 folders in 444 components. Each folder is a nominal patient unit.

The same 2,000 component bootstrap draws were used across models for each outcome set. Intervals are 95% percentile intervals. Each folder contributes equally to the folder-weighted means regardless of how many eligible frames it contains. All frame and folder intervals are in the [aggregate CSV](far_results.csv).

| Model | Dice by folder | IoU by folder | Normal FP by folder | Normal FP ≥100 px by folder |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 0.329 (0.289–0.369) | 0.247 (0.212–0.281) | 90.8% (89.8%–91.8%) | 89.3% (88.3%–90.4%) |
| LR-ASPP MobileNetV3 | 0.592 (0.547–0.636) | 0.496 (0.454–0.538) | 59.3% (57.5%–60.9%) | 57.6% (55.8%–59.3%) |
| UNeXt | 0.280 (0.246–0.313) | 0.199 (0.171–0.228) | 96.4% (95.8%–97.0%) | 95.8% (95.1%–96.5%) |
| EGE-UNet | 0.299 (0.266–0.333) | 0.211 (0.184–0.240) | 99.8% (99.7%–99.9%) | 99.8% (99.7%–99.9%) |
| PraNet | 0.269 (0.233–0.306) | 0.198 (0.168–0.229) | 96.9% (96.4%–97.3%) | 96.3% (95.7%–96.7%) |
| UltraLight VM-UNet | 0.282 (0.248–0.316) | 0.201 (0.172–0.230) | 99.7% (99.6%–99.9%) | 99.7% (99.5%–99.8%) |

### Empty predictions and boundaries

Empty predictions on positive images receive zero overlap. Contour metrics require both contours and can look better when difficult images yield empty predictions. HD95 is in native pixels. BF2 uses a two-pixel tolerance. A dash indicates no eligible pair.

| Model | Empty / 432 | Contour pairs | Mean HD95 | Mean BF2 |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 14 | 418 | 226.2052 | 0.0650 |
| LR-ASPP MobileNetV3 | 22 | 410 | 106.5646 | 0.1532 |
| UNeXt | 1 | 431 | 246.4173 | 0.0572 |
| EGE-UNet | 0 | 432 | 211.2246 | 0.0365 |
| PraNet | 6 | 426 | 222.2884 | 0.0537 |
| UltraLight VM-UNet | 0 | 432 | 227.1708 | 0.0451 |

### Normal-frame predictions

Any foreground counts as a false positive. The secondary gate requires one eight-connected region of at least 100 native pixels. The two all-frame columns include all 7,749 normal frames, including repeats. Positive-frame results do not change. These rates cannot establish video alarms per minute or patient-level specificity.

| Model | Any FP / 7,662 | Any FP (95% CI) | FP ≥100 px (95% CI) | Any FP, all | FP ≥100 px, all |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 6974 | 91.0% (90.1%–91.9%) | 89.4% (88.5%–90.4%) | 90.77% | 89.13% |
| LR-ASPP MobileNetV3 | 4431 | 57.8% (56.2%–59.6%) | 56.2% (54.6%–57.9%) | 57.54% | 55.94% |
| UNeXt | 7408 | 96.7% (96.1%–97.2%) | 96.2% (95.7%–96.7%) | 96.43% | 95.96% |
| EGE-UNet | 7652 | 99.9% (99.8%–99.9%) | 99.8% (99.7%–99.9%) | 99.65% | 99.61% |
| PraNet | 7428 | 96.9% (96.5%–97.3%) | 96.3% (95.8%–96.7%) | 96.71% | 96.06% |
| UltraLight VM-UNet | 7645 | 99.8% (99.7%–99.9%) | 99.7% (99.6%–99.8%) | 99.56% | 99.51% |

Primary controls comprise 4,742 frames from normal-only folders and 2,920 frames from folders with at least one positive image. The CSV includes separate rates for both subgroups. No FAR outcome was used to choose the model snapshots, learning rates or thresholds. Adaptation to these findings would require another external cohort for confirmation.

| Model | Normal-only folders, any FP | Normal-only, ≥100 px | Positive folders, any FP | Positive folders, ≥100 px |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 91.06% | 89.54% | 90.96% | 89.28% |
| LR-ASPP MobileNetV3 | 57.36% | 55.82% | 58.60% | 56.92% |
| UNeXt | 96.46% | 95.95% | 97.05% | 96.64% |
| EGE-UNet | 99.87% | 99.83% | 99.86% | 99.83% |
| PraNet | 96.94% | 96.33% | 96.95% | 96.23% |
| UltraLight VM-UNet | 99.81% | 99.79% | 99.73% | 99.62% |

### Check the published aggregates

Run with Python 3.12 or later in the repository root. These offline commands verify split membership, trial identities, learning-rate selection, summary consistency and integrity against the original aggregate digests. Pixel-level reproduction requires authorised data and private weights or a new training run. New runs can differ due to CUDA and software changes.

~~~sh
python verify_splits.py
python verify_pilot.py
python verify_n3_splits.py
python verify_n3_search.py --freeze-sha256 1fac5ff66de102edf5107e3af1d46bb623d98b77efb27fea5bd453658a8a64e2
python verify_far.py --aggregate-sha256 f8508e1da579892b443da9d18f740ce97d0defd738b19d22d22a3aeb857dc9ad
~~~
