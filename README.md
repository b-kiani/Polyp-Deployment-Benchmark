# Polyp Deployment Benchmark

**N3 · Kvasir-SEG learning-rate search and FAR-POLYP-SEG external validation**

How much does the learning-rate search affect the validation score of six polyp segmenters under the same training budget? How do the frozen checkpoints transfer to a second centre? The [N3 protocol](N3_PROTOCOL.md) describes this short-budget experiment. The [deployment protocol](PROTOCOL.md) addresses the separate question of whether a model meets a 33.3 ms frame deadline. N3 cannot establish deployment readiness.

This revision records the training and external assessment code before external scoring. The archive [audit](far_audit.json) contains cohort checks only.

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
