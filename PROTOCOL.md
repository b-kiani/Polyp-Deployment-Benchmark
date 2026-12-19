# Polyp segmentation under a frame deadline

**Working protocol.** Can a model chosen from development data and two timing sessions meet a 33.3 ms software pipeline deadline on a third day? The current scope is a Kvasir-SEG engineering pilot. The confirmatory analysis is pending. This document has not been preregistered.

## What the pilot establishes

| Stage | Evidence and permitted use |
|---|---|
| N0 | The archive passed its SHA-256 check. All 1,000 image and mask pairs decoded, with no empty masks or exact repeats of decoded RGB pixels. A one-epoch CPU check on eight examples reproduced logits after checkpoint restoration. Discard these weights. |
| N1c, version 5 | The provisional split keeps 22 candidate pairs together, yielding 978 connected components. Each of three partitions contains 700 training, 100 validation and the same 200 held-out images. No flagged pair crosses a boundary. This check cannot establish patient independence. |
| N2 | Measure the cost of one epoch on partition 1 under a shared training recipe. Verify optimiser step counts and restored logits. Set an equal update budget before comparing scores. Exclude pilot weights, scores and timings from confirmatory estimates. See the [measured results](README.md#observed-training-costs). |

**Holdout history.** N0 trained a disposable two-convolution network on eight images before the split existed. Three later appeared in the provisional 200-image holdout. Their zero-based ordinals were 138, 395 and 719. They are singleton components under the current grouping. N2 used no N0 weights and decoded no test images. The historical split stays fixed for pilot reproduction. Before confirmatory training, quarantine the three [listed components](holdout_exclusions.csv) and any further linked views. With current links this leaves 197 candidate test images. Do not promote development images to replace them. Recheck all components and record a new split hash before the main study.

Treat **N1 versions 2 and 4 as superseded**. The initial screen linked dissimilar views sharing borders or graphics. Version 4 restricted matching to image interiors. Targeted visual review of screen negatives found further possible repeats. Version 5 added precautionary links before any model comparison.

## Split safeguards and review

The revised screen compares grayscale interiors and their horizontal reflections. It evaluates 64-bit perceptual hashes and thumbnail similarity, then checks candidate correspondences using SIFT and a robust homography. Link identical decoded images, pairs with Hamming distance at most 8 and thumbnail correlation at least 0.90, or geometric matches with at least 12 inliers, at least half of matches inlying and at least 3% convex-hull coverage in each crop.

The automated screen produced 17, 17 and 18 links at distance thresholds 4, 6 and 8 respectively. N1c uses the 18 links at threshold 8 plus four visual precautions. The thresholds were revised after reviewing images. Cropping can miss peripheral features. Targeted review cannot estimate the screen's sensitivity.

Before main runs, independently adjudicate candidates and a sampled set of negatives blind to model predictions. Check overlap across every source and use verified study or sequence groups where available. Rebuild all partitions after any changes. Keep the literature split, if evaluated, separate from this group-aware analysis. Time-stamp the approved data, split hashes, analysis code and protocol before fitting confirmatory models. Record deviations.

## Planned tests

| Question | Prediction and contrast |
|---|---|
| Deployment | Screening by pipeline p95 yields more successful third-day choices than screening by mean inference latency. Compare parameter and operation rankings by processor. |
| Generalisation | Rank agreement is lower across centres than across internal repetitions. Requires held-out centres. |
| Temporal stability | Causal smoothing reduces false presence transitions on stable-label clips. Measure onset delay, boundary accuracy and added latency. Requires verified sequence order and spacing. |
| Tuning | A bracketed learning-rate search improves held-out mean Dice over a restricted grid with matched optimiser updates. |

### Selection and timing

Make one choice per supported hardware, runtime and precision at batch 1 and 256 × 256. Use the same eligible models for paired comparisons. Fix the reference partition and initialisation in advance. Under each rule, select the highest validation Dice among candidates meeting the deadline on both calibration days. Break ties by a fixed model order. Abstain when none qualify.

Freeze choices before day three. Success requires a selection whose third-day pipeline p95 is at most 33.3 ms. Report the paired difference in success fractions with equal target weights, listing misses, abstentions and infeasible targets separately. A sustained fit requires every session and the pooled sample to pass.

Time inference and the software pipeline separately over at least 1,000 trials per configuration and mode on each of three days with fresh kernels. Include decode, preprocessing, transfers, inference, thresholding, overlay and host output. Acquisition and physical display remain outside this measurement. Balance order, separate warm-up, synchronise devices and report p50, p95, p99 and peak memory. Record hardware changes, export failures and provider fallback.

### Accuracy and uncertainty

Cross three development partitions with three initialisations. Match batch size, updates, augmentation and validation cadence. Confirm the top two rates using two extra seeds. Resize logits bilinearly to native size and threshold sigmoid at 0.5. Average Dice and IoU per image, weighting centres equally where applicable. Score both-empty masks as 1 and one-empty as 0. For nonempty pairs report HD95 in pixels and boundary F-score at two pixels. Report empty predictions separately.

Resample matched components within centres and whole clips. Cross partition and seed draws across models. Estimate variance components with architecture fixed and partition and initialisation random. Report rank intervals, top-rank frequencies, Kendall tau-b with permutation tests, effect sizes and 95% bootstrap intervals. Adjust within each question using Holm's method. Resample timing blocks within days and show each day separately. Keep comparisons descriptive when independent hosts or sessions are too few.

## Evidence trail

Check the full N0 and N1c summaries, sensitivity table, group constraints, reviewed provisional splits and split checks against their run manifests. Record source and split hashes, model code revisions, initialisation, software versions, hardware, optimiser state and raw samples for each relevant run. Keep source images, case-level review records and restricted outputs private. Publish only material cleared for redistribution.
