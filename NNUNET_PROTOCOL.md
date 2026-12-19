# Supplementary benchmark | nnU-Net 2D on Kvasir-SEG

We added this seventh benchmark on 19 December 2026, after N3 external results and interim N4 development scores were visible. The six-model [N4 comparison](N4_PROTOCOL.md) remains unchanged. This supplement describes an exploratory, budget-limited implementation of [nnU-Net v2.9.0](https://github.com/MIC-DKFZ/nnUNet/releases/tag/v2.9.0). The results measure this complete pipeline under our constraints. They cannot establish an architecture effect or the performance of the default full-budget ensemble.

## Data and training

Apply the [same exclusions](holdout_exclusions.csv) and [partitions](n3_splits.csv) as N4. Verify the archive and split digests before decoding. Leave ordinals 138, 395 and 719 excluded and all 197 common internal test cases sealed. We use neither FAR nor any prior model weights. The [data access instructions](DATA_ACCESS.md) and the grouping limitations of the [N4 protocol](N4_PROTOCOL.md) apply.

For each partition, the nnU-Net fingerprint, plans and preprocessing use only the 700 training pairs. Use the NaturalImage2DIO reader with RGB inputs resized to 256 by 256 by bilinear interpolation and binary training masks resized by nearest neighbour. Train from scratch for seeds 2027, 2028 and 2029 on each of three partitions. Fit the planned 2D network with the official trainer and its loss, optimiser, learning-rate schedule, augmentation, patch sampling and mixed precision. Override the automatic batch size with four and run 50 trainer epochs of 175 iterations. Each fit samples 35,000 patches. Sampling can repeat images. Count successful optimiser steps separately because automatic mixed precision can skip updates. Log the proposed batch size, architecture, patch size and library versions. The worker pins the [official package](https://pypi.org/project/nnunetv2/2.9.0/) by SHA-256. Dependency versions and GPU arithmetic may affect replication.

Use fold `all` on the 700 training cases. The trainer's internal monitoring also samples those cases. Disregard its pseudo-Dice and best checkpoint. The 100 validation pairs remain outside the planner and trainer. The final checkpoint is the only scoring checkpoint. Reload it, verify identical state and require the first four validation score maps to agree to within 0.00001 in absolute value.

## Scoring and reporting

Use the framework preprocessor and sliding-window inference on the 100 validation RGB images. Disable mirroring, ensembling and learned postprocessing. Restore foreground minus background logits to the 256 by 256 grid, setting pixels outside the crop to -30. Interpolate the score bilinearly to the original mask dimensions with align_corners=False. Foreground includes scores at least zero. Reference masks use a threshold of 128. Average image-level Dice and IoU across all 100 cases. Score two empty masks as one, and one empty mask as zero.

Report the nine individual fits, means per partition and means over all nine. Report the sample standard deviation of Dice across fits. The partitions overlap. Keep this separate from the six-model rankings and the paired U-Net learning-rate experiment. No independent test, deployment latency or external-validation claims follow from development scores.

## Reproduction

The first submission stopped in the planner before any fit began. In v2.9.0 the planner uses the augmentation worker count as a PyTorch thread count, which must be positive. The revised notebook sets it to one during planning and restores zero for in-process training augmentation. The splits, seeds, scheduling and scoring remain unchanged. A submission with no completed fits now raises an error. Partial results remain recoverable and do not qualify as a completed benchmark.

1. Run `python verify_nnunet.py` using Python 3.12 or later to check the public inputs. The [notebook](N4_nnUNet.ipynb) embeds its worker and downloads verified source data at runtime.
2. Use a private Kaggle notebook with internet enabled and two T4 GPUs. Run all cells once. Keep all private outputs. If interrupted, retain completed fits and rerun only missing fits by setting PRIOR to the attached output directory. Each incomplete fit restarts with the specified seed. Preserve original private checkpoint directories across retries.
3. Require a complete nine-record output and two successful worker exits. Check the SHA-256 of nnunet_results.json against NN7_COMPLETE. Place that file beside the verifier and run `python verify_nnunet.py --require-results`. A pass checks the reported records. It cannot inspect private checkpoint bytes or independently prove file access.

Cite Isensee F, Jaeger PF, Kohl SAA, Petersen J and Maier-Hein KH. [nnU-Net, a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z). Nature Methods 18, 203–211 (2021).
