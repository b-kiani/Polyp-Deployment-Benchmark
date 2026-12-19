# N4 results | Kvasir-SEG development data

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

## Reproduction and verification

We committed the [N4 training protocol](N4_PROTOCOL.md), [worker](N4.ipynb), [63-fit plan](n4_plan.json) and [analysis code](summarise_n4.py) before training in revision `86a1ea245208779a4ec16fad57130e6f1c073648`. These are descriptive development analyses. No test-based selection was performed.

Both batches used Tesla T4 GPUs and PyTorch 2.10.0+cu130. Each fit used four images per batch and 8,750 updates. We reconstructed all 63 training identities and checked the final weights by reloading them in Kaggle. Maximum absolute difference between the original and restored logits on the four validation examples was 0. The logs indicate 0 fits resumed from partial checkpoints. Summed worker time across fits was 27.55 hours. Workers overlapped, so this quantity differs from wall time and quota usage.

The [full results](n4_results.json) contain curves, initialisation and checkpoint hashes, runtimes, validation results and restoration errors. See [development means](n4_validation.csv) and [paired controls](n4_unet_pairs.csv). From a local checkout, use `python verify_n4.py --require-results` with Python 3.12 or later to check completeness. The verifier cannot reproduce pixels or inspect private weights.

### Final validation Dice by partition and seed

| Partition | Seed | U-Net | LR-ASPP MobileNetV3 | UNeXt | EGE-UNet | PraNet | UltraLight VM-UNet | U-Net control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2027 | 0.7958 | 0.8701 | 0.7227 | 0.6421 | 0.8263 | 0.6872 | 0.7757 |
| 1 | 2028 | 0.7613 | 0.8644 | 0.7569 | 0.6532 | 0.8284 | 0.6846 | 0.7866 |
| 1 | 2029 | 0.7853 | 0.8694 | 0.7715 | 0.6663 | 0.8107 | 0.6956 | 0.7978 |
| 2 | 2027 | 0.7845 | 0.8841 | 0.7174 | 0.6214 | 0.8149 | 0.7348 | 0.8100 |
| 2 | 2028 | 0.8013 | 0.8888 | 0.7638 | 0.6157 | 0.7882 | 0.6595 | 0.8116 |
| 2 | 2029 | 0.7797 | 0.8662 | 0.7462 | 0.5922 | 0.7987 | 0.6653 | 0.8028 |
| 3 | 2027 | 0.7563 | 0.8522 | 0.7216 | 0.5951 | 0.8005 | 0.6537 | 0.7698 |
| 3 | 2028 | 0.7581 | 0.8444 | 0.7236 | 0.6464 | 0.8006 | 0.6348 | 0.7706 |
| 3 | 2029 | 0.7606 | 0.8641 | 0.6998 | 0.6033 | 0.7719 | 0.6422 | 0.7439 |

### U-Net validation contrast

| Partition | Seed | Wide Dice | Restricted Dice | Difference |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2027 | 0.7958 | 0.7757 | +0.0201 |
| 1 | 2028 | 0.7613 | 0.7866 | -0.0252 |
| 1 | 2029 | 0.7853 | 0.7978 | -0.0125 |
| 2 | 2027 | 0.7845 | 0.8100 | -0.0254 |
| 2 | 2028 | 0.8013 | 0.8116 | -0.0103 |
| 2 | 2029 | 0.7797 | 0.8028 | -0.0231 |
| 3 | 2027 | 0.7563 | 0.7698 | -0.0136 |
| 3 | 2028 | 0.7581 | 0.7706 | -0.0124 |
| 3 | 2029 | 0.7606 | 0.7439 | +0.0166 |
