# N3 · Learning-rate selection and external assessment

**Selection plan.** N3 asks whether a wider search changes the preferred learning rate for each model under a fixed update budget. N2 supplied engineering checks only. Start each N3 trial from the specified initialisation, without reusing N2 checkpoints.

## Development cohort

Use partition 1 of `n3_splits.csv`. The original 700 Kvasir-SEG training and 100 validation assignments are unchanged. Three singleton images used in the earlier N0 smoke check later appeared in the provisional test set. Quarantine those images from every role in all three partitions, preserving the 22 grouping constraints. Run `python verify_n3_splits.py` before training. Keep the remaining **197 internal test images sealed** throughout N3.

## Matched training and selection

Train at 256 × 256 in FP32 with batches of four for five epochs, giving 875 optimiser updates per rate and seed. Use the N2 shared recipe with AdamW, weight decay 0.0001, equal weighting of binary cross-entropy with logits and soft Dice loss, and gradient norm clipping at 1. Keep image order and horizontal flips fixed across trials. Vary the initialisation seed. LR-ASPP uses an ImageNet-pretrained backbone. All other models start without pretrained weights. GPU operations can be nondeterministic. The verifier checks matched initialisation fingerprints across rates for each model and seed.

1. **Screen.** Use seed 2027 for rates 0.00003, 0.0001, 0.0003, 0.001, 0.003 and 0.01. The restricted grid contains 0.0003, 0.001 and 0.003. Reuse shared trials. If the winning wide-grid rate is an endpoint, divide the minimum or multiply the maximum by three, then rerank. Allow up to two extensions per end.
2. **Score.** Rank by mean per-image validation Dice at the final epoch. Resize logits bilinearly to each native mask size with `align_corners=False`. Predict foreground at logits ≥ 0. Read reference masks with Pillow in grayscale and threshold at 128. Break exact ties in favour of the smaller rate.
3. **Confirm.** For each grid separately, confirm the top two rates with seeds 2028 and 2029. Reuse overlapping trials. Select the higher mean final-epoch Dice across all three seeds, breaking ties by smaller rate. Flag an optimum at an outer search boundary as unresolved. Record nonfinite trials as divergent and exclude them from ranking. Flag any missing confirmation. Never substitute a partial mean for a complete three-seed result.

Report per-seed validation scores, selected rates, boundary status, divergences and search cost. Differences on the same validation set used for selection are descriptive.

## External assessment

Freeze the chosen wide-grid rate per model and use its **seed 2027 final-epoch checkpoint**. Verify the [FAR-POLYP-SEG release](https://doi.org/10.5281/zenodo.20284781), patient grouping, mask pairing, overlap and eligibility before scoring. The expected inventory of 432 positive images and 7,749 controls is subject to verification. Report actual eligible counts, exclusions and discrepancies. Never select a rate, checkpoint, model or threshold using external scores.

Use the native-resolution rule above. Report Dice and IoU on positive images separately from false-positive behaviour on verified controls. Give both image-weighted and patient-weighted summaries, averaging images within patient before weighting patients equally. Use the released patient folders as nominal patient identifiers. The audit amendment below specifies how to handle folders linked by the same image.

N3 describes external performance at a short training budget and a single fixed seed. N4 is a separate main training study. Freeze its choices before inspecting FAR outcomes to preserve independence. If FAR results inform any N4 change, disclose that adaptation and reserve an independent cohort for confirmatory external evaluation.


## External audit amendment

This amendment was made during Kvasir training **before any FAR model scores were computed**. The first CPU audit stopped at a cross-folder duplicate check. We retained the original data and training procedure. We changed external eligibility and resampling to account for that observation. The amendment records a decision made after the data audit.

- **Integrity.** Verify the [FAR-POLYP-SEG release](https://doi.org/10.5281/zenodo.20284781) SHA-256, patient folder inventory and exact one-to-one filename matches between positive images and masks. Decode the raw images. Never use annotated overlays as inputs. Require every positive mask to match the native image size with both foreground and background after grayscale thresholding at 128. Only explicit Healthy labels supply controls.
- **Overlap with Kvasir.** Compare file hashes and hashes of the image size followed by decoded RGB bytes against the 1,000 private source fingerprints from N0. Inspect only the 800 development images for additional approximate matching. Flag an interior-crop DCT distance of eight bits or less when the same orientation also reaches normalised thumbnail correlation 0.90 or greater. Check reflections. Image similarity cannot establish patient independence or detect all shared scenes.
- **Primary population.** Of 8,181 FAR frames, 38 groups of exactly repeated RGB frames involved 87 occurrences. Of these groups, 37 spanned patient folders. Exclude every occurrence in all 38 groups. Keep all 8,094 singleton frames. Exclude no case based on any prediction. The all-frame scores retain every occurrence as a separate sensitivity analysis.
- **Uncertainty.** Join patient folders sharing any repeated RGB image, transitively, before removing the repeated images. Retain the resulting links when resampling. Estimate image-weighted means and means giving equal weight to each contributing patient folder. Resample linked components with replacement, including all eligible frames from all member folders. Recompute both means on each of 2,000 matched draws. Report percentile intervals at 2.5% and 97.5%. Use NumPy's default_rng with seed 2027 for positives and 2028 for controls. Draw only from components represented in the outcome. These intervals do not cover uncertainty from model initialisation, centre selection or the search itself. Folder labels do not establish distinct patient identities.
- **Endpoints.** On positives, report mean Dice and IoU, assigning zero to empty predictions. For nonempty pairs only, report the mean of per-image 95th percentiles of pooled bidirectional Euclidean contour distances in native pixels and the contour F-score at two pixels. Use four-neighbour contours. Report the empty-prediction count separately. On controls report the fraction with any foreground and the fraction with at least one eight-connected component of 100 or more native pixels. Report both normal-only patients and controls from patients with any positive image in the original release. Normal-frame rates are per image and do not measure per-procedure alarms.
- **Independence.** Apply one fixed model snapshot per architecture. Keep the single external centre outside selection. Full-release sensitivity means use the same predictions and threshold. Reproducing a new N3 run may change the checkpoint digests. Supply its own freeze digest to the [evaluation notebook](N3_FAR.ipynb).

See the [cross-source audit](N3_FAR_Audit.ipynb), [aggregate audit](far_audit.json) and [dataset paper](https://doi.org/10.1007/s10278-026-02268-5). The released ordinals and digests contain no raw filenames or patient mappings.
