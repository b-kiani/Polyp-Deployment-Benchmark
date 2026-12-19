# Polyp Deployment Benchmark

## Seventh benchmark | nnU-Net 2D

The [separate nnU-Net protocol](NNUNET_PROTOCOL.md) uses the same development partitions, seeds and scheduled iterations. It keeps the framework's training recipe and excludes this supplementary analysis from the main six-model rankings. [Training notebook](N4_nnUNet.ipynb) · [Verification code](verify_nnunet.py)

Across [nine supplementary fits](NNUNET_RESULTS.md), the budget-limited 2D pipeline averaged **0.8162 validation Dice** (SD 0.0178) and **0.7366 IoU** on Kvasir-SEG. These development scores cover three overlapping partitions and three seeds. The internal test set remains sealed.

## N4 | Full training on Kvasir-SEG

The [N4 protocol](N4_PROTOCOL.md) fixes 50 epochs per fit across three development partitions and three initialisations. The [schedule](n4_plan.json) covers 54 main fits and nine paired U-Net controls. The three exposed images stay excluded and the remaining 197 internal test images stay sealed. [Training notebook](N4.ipynb) · [Plan and results checks](verify_n4.py) · [Development analysis](summarise_n4.py)

All 54 main fits and nine matched U-Net controls completed 50 epochs each, for 551,250 optimiser updates. We compared the six main models by final-epoch validation Dice across all nine partition and seed combinations. **LR-ASPP MobileNetV3** had the highest observed mean (0.8671). Only LR-ASPP used an ImageNet-pretrained backbone. These results cannot isolate the effect of architecture.

| Model | Rate | Dice | SD | IoU | P1 Dice | P2 Dice | P3 Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 3e-05 | 0.7759 | 0.0172 | 0.6880 | 0.7808 | 0.7885 | 0.7583 |
| LR-ASPP MobileNetV3 | 0.0003 | 0.8671 | 0.0138 | 0.7950 | 0.8680 | 0.8797 | 0.8536 |
| UNeXt | 0.001 | 0.7359 | 0.0244 | 0.6464 | 0.7504 | 0.7424 | 0.7150 |
| EGE-UNet | 0.001 | 0.6262 | 0.0269 | 0.5175 | 0.6539 | 0.6098 | 0.6149 |
| PraNet | 0.0003 | 0.8045 | 0.0180 | 0.7272 | 0.8218 | 0.8006 | 0.7910 |
| UltraLight VM-UNet | 0.001 | 0.6731 | 0.0310 | 0.5616 | 0.6891 | 0.6865 | 0.6436 |
| U-Net (control) | 0.0003 | 0.7854 | 0.0224 | 0.6972 | 0.7867 | 0.8081 | 0.7614 |

P1–P3 are development partitions. Each row averages nine fits. Each partition column averages three initialisations. SD is the sample standard deviation of nine final validation Dice scores. These scores come from overlapping development samples. Partition 1 also informed the N3 learning-rate search.

The wider search changed only U-Net's rate. Its mean paired validation difference (wide minus restricted) was **-0.0095**. The wide rate led in 2 of nine comparisons, with 0 ties. The other five models have no additional control fits because the two searches chose identical rates.

N4 kept the 197 common internal test images sealed and the three exposed examples excluded. It did not score FAR or measure deployment latency. The earlier N3 external estimates use different checkpoints. Do not attribute those estimates to N4.

[Full N4 results](N4_RESULTS.md)

**N3 · Kvasir-SEG learning-rate search and FAR-POLYP-SEG external validation**

How much does the learning-rate search affect the validation score of six polyp segmenters under the same training budget? How do the frozen checkpoints transfer to a second centre? The [N3 protocol](N3_PROTOCOL.md) describes this short-budget experiment. The [deployment protocol](PROTOCOL.md) addresses the separate question of whether a model meets a 33.3 ms frame deadline. N3 cannot establish deployment readiness.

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

See the [complete results and reproducibility notes](N3_RESULTS.md), [trial curves](n3_trials.json), [frozen choices](n3_freeze.json) and [external estimates with 95% intervals](far_results.csv).

## Reproduce N3

1. Read [data access and attribution](DATA_ACCESS.md). Run `python verify_n3_splits.py` from this directory. Use the [N3 assignments](n3_splits.csv). Ordinals 138, 395 and 719 were exposed in N0 and are excluded from all partitions. Each retains 700 training and 100 validation images and the same **197 sealed internal test images**. Kvasir-SEG patient independence remains unverified.
2. Import [N3](N3.ipynb) into a private Kaggle notebook with T4 x2 and internet enabled. It reconstructs both split digests, reads partition 1 development data and runs two workers in the N2 software environment described below. Retain the two output folders privately. Require two passing workers and the final six-model freeze digest. Hold the learning rates, snapshots and thresholds fixed.
3. Run the [FAR audit](N3_FAR_Audit.ipynb) in a private CPU notebook with internet enabled and a private N0 or N1c pairs.csv attached. The original run supplied only the two fingerprint columns of that file in memory. The public notebook reads them from the attachment and verifies the same combined digest. Check the [observed counts and overlap screen](far_audit.json). Investigate any alerts before scoring.
4. Attach the saved N3 output to [N3 FAR](N3_FAR.ipynb) as a private notebook input. Set the expected freeze digest to the one printed by your own training job. Run with internet and a T4 x2 runtime. The evaluation uses one GPU, checks all checkpoint digests, rebuilds the models and scores all eligible FAR frames. Keep all weights, private per-frame records and logs off GitHub. Never feed FAR scores back into N3.
5. Cite [Kvasir-SEG](https://doi.org/10.1007/978-3-030-37734-2_37), [FAR-POLYP-SEG](https://doi.org/10.5281/zenodo.20284781), the [FAR dataset paper](https://doi.org/10.1007/s10278-026-02268-5) and all used model sources. The FAR authors released the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We resize the input and binarise JPEG reference masks at 128 for evaluation.

## Historical N2 training pilot

## Reproduce the pilot

1. Run `python verify_splits.py` and `python verify_pilot.py` from this directory. These offline checks require only the Python standard library. They verify the published tables and the correspondence between training and split records.
2. Read [data access and citations](DATA_ACCESS.md). Obtain Kvasir-SEG from Simula. The notebooks can fetch the original archive or accept its path via `ARCHIVE`. They stop on an unexpected archive digest, except that N0 can report a synthetic diagnostic if retrieval fails. A synthetic run does not clear the data check.
3. Import [N0](N0.ipynb) into a private Kaggle CPU notebook with internet enabled. Leave `SMOKE_TEST = True` to reproduce the eight-example diagnostic. Require a verified archive and a passing recovery check. Discard its weights.
4. Import [N1](N1.ipynb) into a fresh CPU notebook. Test the small mode first, then set `SMOKE_TEST = False` for the reviewed N1c split. Check that the private file `reviewed_provisional_splits.csv` has SHA-256 `76f2cd0ec00d8489952e203bfce722b5dcbd13ad234bc7e125c867cf984aa0d6`. This is the digest of the original identifier-based file. Public CSVs use ordinals and have their own checksums.
5. Import [N2](N2.ipynb) into a fresh **private GPU T4 x2** Kaggle session with internet enabled. Use Linux x86_64, Python 3.13 and CUDA 13. The notebook starts in full pilot mode. It installs pinned PyTorch, torchvision, Triton and two hash-checked extension wheels in a temporary folder. The child process uses only the first GPU. It reconstructs the verified split before opening development images. Require six passes, zero failures and zero test examples decoded in `N2_SUMMARY`. Check `UL_PARITY` and `UL_DISPATCH` as well.

## Observed training costs

One Kaggle Tesla T4, FP32, 256 × 256 pixels, batch size 4, partition 1, seed 2027. Each model saw the same 700 training examples for 175 AdamW updates, followed by 100 validation examples. The joint run used PyTorch 2.10.0+cu130. Kaggle reported 257.8 seconds for the saved version.

| Model in execution order | Parameters | ms/update | Training images/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| U-Net reference | 31,037,633 | 379.45 | 10.54 | 4,851.9 |
| LR-ASPP MobileNetV3-Large | 3,218,138 | 30.67 | 130.41 | 349.7 |
| UNeXt | 1,471,921 | 24.19 | 165.36 | 223.7 |
| EGE-UNet | 53,374 | 57.76 | 69.25 | 185.1 |
| PraNet | 32,547,319 | 131.39 | 30.44 | 1,085.6 |
| UltraLight VM-UNet | 49,457 | 74.12 | 53.96 | 111.2 |

The [aggregate CSV](pilot.csv) uses seconds and bytes. The [manifest](pilot_manifest.json) records versions, upstream revisions, source hashes and the training configuration. All six models restored 175 optimiser steps and reproduced the logits on two validation images with zero observed maximum absolute difference after parameter zeroing and optimiser-state clearing. This tests an in-process reload. A fresh-process interruption test remains outstanding.

Mean step time excludes five warm-up updates, checkpoint saves and validation. It includes batch transfer from preprocessed host memory, flips, normalisation, forward and backward passes, loss, gradient clipping, optimiser and device synchronisation. Total training seconds include warm-up. Peak memory is the PyTorch CUDA allocation peak measured through validation. These estimates come from one host session in a fixed order. The per-step rates cannot establish a frame deadline or architecture ranking.

## Estimate training time

Run `python plan_compute.py --epochs 10 --groups 9 --sessions 9` for an illustrative 54-fit schedule across three partitions and three seeds. The example assigns 1,750 updates to every fit. It does not set the final training budget. The calculation charges measured session setup, first-epoch cost, subsequent steady-state updates, validation and checkpoint time. It shows a 20% planning reserve separately. Recheck the estimate after any change to hardware, data volume, resolution, software or batch size.

## Model provenance and limits

The U-Net is a local engineering reference. The [torchvision LR-ASPP](https://github.com/pytorch/vision) backbone uses ImageNet-1K V1 weights. The adapters fetch the authors' [UNeXt](https://github.com/jeya-maria-jose/UNeXt-pytorch), [EGE-UNet](https://github.com/JCruan519/EGE-UNet) and [PraNet](https://github.com/DengPingFan/PraNet) sources at fixed commits. Review upstream terms and the adapter code before execution. PraNet is limited to research and education. Its Res2Net backbone starts from random weights and the last lateral output supplies the loss. EGE-UNet retains the bridge and exposes the final logits. All models use a binary cross-entropy and soft Dice objective with equal weights and no auxiliary losses. These are shared training settings. Original published recipes differ.

[UltraLight VM-UNet](https://github.com/wurenkai/UltraLight-VM-UNet) uses the authors' model source with modern [Mamba](https://github.com/state-spaces/mamba) and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) builds. The original Kaggle environment had PyTorch 2.11 without a matching pair of these extensions. A five-model run there and an isolated UltraLight check preceded this common-environment run. Only the common run contributes to the table. A small selective scan fixture checks the forward pass and eight gradients against the PyTorch reference. Counters record calls to the CUDA scan during model execution. Full-network parity and original-recipe replication remain unverified.

The in-memory training order and flips are seeded. GPU interpolation gradients may be nondeterministic. Cross-run bitwise identity is unverified. Validation scores at resized resolution serve only as private diagnostics. The pilot weights must be discarded for confirmatory work.

## Split history

[Provisional assignments](provisional_splits.csv) use zero-based positions in the lexicographically sorted list of source image stems. Component numbers follow first appearance. [Grouping constraints](split_constraints.csv) preserve 18 automated and four precautionary visual links. Patient independence remains unknown.

N2 decoded **zero test images**. N0 ran before the split existed. Three of its disposable training examples later entered the historical 200-image holdout. [The exclusion list](holdout_exclusions.csv) flags all three singleton groups. N3 now removes those three and keeps the remaining 197 sealed. The published pilot split preserves the original assignments so this run can be reproduced.

## Data and attribution

The repository contains no source images, masks, checkpoints, login information or private run logs. Researchers obtain data directly from the custodians and follow each upstream licence. No dataset approval is implied by this release.

Please cite Debesh Jha et al., [Kvasir-SEG: A Segmented Polyp Dataset](https://doi.org/10.1007/978-3-030-37734-2_37), MultiMedia Modeling, 2020, pp. 451–462, and the original authors of the models used. For a paper, cite the exact repository commit used to produce each analysis.
