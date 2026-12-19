# Supplementary validation | nnU-Net 2D

The nine final nnU-Net fits averaged **0.8162 validation Dice** (sample SD 0.0178) and **0.7366 IoU** on Kvasir-SEG. Mean Dice by partition was 0.8328, 0.8094 and 0.8064. The three overlapping validation sets contain 264 distinct images. The SD describes variation across fits.

This seventh benchmark uses the [separate budget-limited protocol](NNUNET_PROTOCOL.md). We trained one model from scratch per fit, with no test-time mirroring or ensemble. Each partition used 700 training images for planning and training. After 50 epochs, we reloaded the final checkpoint and evaluated 100 separate validation images. We averaged image-level scores within each fit and weighted all nine fits equally. The 197 internal test images stayed sealed. The three exclusions were unchanged. We did not evaluate these checkpoints on FAR-POLYP-SEG or measure inference latency.

The nnU-Net v2.9.0 planner selected the same 2D PlainConvUNet with 33,472,396 parameters and a patch size of 256 by 256 pixels in all three partitions. We fixed the batch size at four as specified in the study protocol. The automatic planner suggested 35. We ran PyTorch 2.11.0+cu130 on two Tesla T4 GPUs.

| Partition | Seed | Mean Dice | Mean IoU | Optimiser steps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2027 | 0.8443 | 0.7658 | 8,750 |
| 1 | 2028 | 0.8295 | 0.7480 | 8,750 |
| 1 | 2029 | 0.8247 | 0.7436 | 8,750 |
| 2 | 2027 | 0.8157 | 0.7406 | 8,750 |
| 2 | 2028 | 0.7874 | 0.7099 | 8,750 |
| 2 | 2029 | 0.8251 | 0.7545 | 8,750 |
| 3 | 2027 | 0.8047 | 0.7214 | 8,750 |
| 3 | 2028 | 0.8193 | 0.7350 | 8,750 |
| 3 | 2029 | 0.7953 | 0.7109 | 8,750 |

The optimiser completed 78,750 updates over 78,750 scheduled iterations. We counted updates with a PyTorch post-step hook. For each fit we compared score maps on four validation images before and after reloading the checkpoint. The maximum absolute difference across all checks was 0.

Both workers finished successfully. The nine records reconstructed from the run log matched the saved results file byte for byte. Its SHA-256 was `1c9087c0dd970302e4b03c5630d6079bd3acff8b0069e13e72711d15916ffcef`.

The [full records](nnunet_results.json) include the planner settings, package versions, runtime, initialisation, plan and weight digests. The [compact table](nnunet_validation.csv) contains one record per fit. Run `python verify_nnunet.py --require-results` to check the nine records against the notebook and the published assignments.

The supplementary pipeline has different augmentation, optimisation, precision and sampling from the [six-model study](N4_PROTOCOL.md). Its scores describe this implementation and training budget. The original comparison and paired U-Net analysis remain unchanged.
