# Test report · `artifacts_real`

Data: `data\real` · held-out patient-level test split · 287 images (241 patients), 0 rejected by the quality gate as unusable. Every image went through the full served pipeline (4670 ms/image on CPU).

## Overall

| Metric | Value | 95 % CI (patient bootstrap) |
|---|---|---|
| ACCURACY | 0.913 | 0.875–0.9472 |
| Macro F1 | 0.911 | 0.8714–0.9457 |
| MCC | 0.824 | 0.7445–0.8919 |
| AUC | 0.961 | 0.9338–0.982 |

Calibration: ECE 0.053, Brier 0.071.

| Operating point | Threshold | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|
| Default | 0.50 | 92.6% | 90.3% | 87.6% | 94.3% |
| Screening (≥90 % sens. on validation) | 0.51 | 92.6% | 90.3% | 87.6% | 94.3% |
| Balanced (Youden) | 0.34 | 95.1% | 82.4% | 80.0% | 95.8% |

## Decision policy as served

| Decision | Cases | OPMD/OCA among them |
|---|---|---|
| refer | 92 (32%) | 97% |
| indeterminate | 74 (26%) | 42% |
| routine | 121 (42%) | 2% |

OPMD/OCA cases sent to routine review (missed): **2 of 122**.


## By source / site

| Group | Images | OPMD share | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|---|
| CODE | 116 | 2% | 98.3% | 0.0% | 100.0% | 0.553 |
| OralTriD | 171 | 70% | 86.5% | 94.2% | 68.6% | 0.901 |

## By lesion type

| Group | Images | OPMD share | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|---|
| OPMD | 1 | 100% | 0.0% | 0.0% | 0.0% | – |
| benign ulcer | 51 | 0% | 68.6% | 0.0% | 68.6% | – |
| leukoplakia | 67 | 100% | 95.5% | 95.5% | 0.0% | – |
| lichen planus | 53 | 100% | 92.5% | 92.5% | 0.0% | – |
| normal | 85 | 0% | 100.0% | 0.0% | 100.0% | – |
| oral cancer | 1 | 100% | 0.0% | 0.0% | 0.0% | – |
| variation of normal | 29 | 0% | 100.0% | 0.0% | 100.0% | – |

## Encoder comparison (selection on validation only)

| Encoders | Val AUC | Val MCC | Test AUC | Test MCC |
|---|---|---|---|---|
| MobileNetV3-L | 0.938 | 0.793 | 0.956 | 0.794 |
| ConvNeXt-T | 0.949 | 0.808 | 0.962 | 0.786 |
| DINOv2 ViT-S/14 | 0.933 | 0.841 | 0.946 | 0.751 |
| MobileNetV3-L + ConvNeXt-T | 0.954 | 0.793 | 0.964 | 0.822 |
| MobileNetV3-L + DINOv2 ViT-S/14 | 0.944 | 0.809 | 0.960 | 0.798 |
| ConvNeXt-T + DINOv2 ViT-S/14 **(served)** | 0.948 | 0.839 | 0.961 | 0.824 |
| MobileNetV3-L + ConvNeXt-T + DINOv2 ViT-S/14 | 0.951 | 0.816 | 0.964 | 0.788 |
| Concatenated features | 0.957 | 0.824 | 0.961 | 0.766 |

Flip test-time augmentation: test AUC 0.959 → 0.961, MCC 0.810 → 0.824 (feature-level evaluation during training).

Robustness (moderate degradation chain (blur / noise / JPEG / low-res / lighting), same test images): AUC 0.961 clean → 0.944 degraded, accuracy 0.913 → 0.854.


## Conformal prediction sets (90 % target, class-conditional, calibrated on validation)

| Measure | Value |
|---|---|
| Coverage, all test images | 92.3% |
| Coverage, OPMD/OCA images | 90.2% |
| Coverage, benign/normal images | 93.9% |
| Single-class sets (decisive) | 95.8% |
| Both classes (not safe to rule out) | 4.2% |
| Empty sets | 0.0% |
| Accuracy on single-class sets | 92.0% |

## Explanation localisation (120 OPMD test photos with expert lesion masks)

Pointing game: does the map's hottest pixel fall on the annotated lesion (±15 px)? Mass: share of the map inside the lesion.

| Map | Pointing-game hit rate | Mass inside lesion |
|---|---|---|
| Grad-CAM (encoder ensemble) | 50.0% | 16.2% |
| Occlusion sensitivity (full ensemble) | 33.3% | 12.2% |
| Attention pooling (paper encoder) | 14.2% | – |
| Random point (baseline) | 12.8% | 7.7% (lesion area) |
| Image centre (baseline) | 85.0% | – |

## Cross-validation (from training)

| Metric | Mean ± SD | 95 % CI |
|---|---|---|
| accuracy | 0.920 ± 0.022 | 0.894–0.947 |
| f1 | 0.920 ± 0.022 | 0.892–0.947 |
| mcc | 0.842 ± 0.043 | 0.788–0.895 |
| auc | 0.968 ± 0.017 | 0.947–0.990 |

Leave-one-site-out (train on the other sources, test on this one):

| Held-out source | Images | Accuracy | MCC | AUC |
|---|---|---|---|---|
| site CODE held out | 575 | 0.470 | 0.110 | 0.772 |
| site OralTriD held out | 808 | 0.281 | -0.024 | 0.385 |

Out-of-fold predictions split by source (each image scored by a model that never saw it or its duplicates):

| Source | Images | OPMD | Accuracy | MCC | AUC |
|---|---|---|---|---|---|
| CODE | 575 | 16 | 0.969 | 0.301 | 0.735 |
| OralTriD | 808 | 581 | 0.886 | 0.7075 | 0.923 |

## Leakage audit

Perceptual-hash scan (dHash, ≤10/256 bits): 25 near-duplicate photo pairs filed under different patient ids; 15 of them straddled train/val/test in the previous split. They are now merged into one group each (1228 ids → 1203 groups) before splitting, and every split, CV fold and bootstrap respects the groups.

Multi-source fix during training: {'enabled': True, 'metadata_dropout': 0.5}.

> Research prototype, not a medical device. Results on public datasets are not a clinical validation.
