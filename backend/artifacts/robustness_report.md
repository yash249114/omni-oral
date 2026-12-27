# Degraded test-set accuracy

Held-out patient-level test split, 323 images, each degraded with a fixed seed. Severity rows apply a random chain of 1-4 degradations; the lower rows apply one degradation at severe strength. Synthetic data: this validates robustness of the pipeline, not clinical accuracy.

| Condition | Clean-trained (before) | Clean-trained + quality gate | Robust model | Robust + quality gate (served) | Flagged unusable | Acc. on usable |
|---|---|---|---|---|---|---|
| Clean | 82.0% | 81.7% | 83.9% | 83.9% | 0% | 83.9% |
| Mild | 79.9% | 77.7% | 80.8% | 79.9% | 0% | 79.9% |
| Moderate | 71.8% | 71.8% | 77.1% | 76.5% | 1% | 76.2% |
| Severe | 60.7% | 65.6% | 76.5% | 75.8% | 2% | 75.8% |
| Gaussian blur | 74.3% | 75.5% | 75.5% | 75.5% | 0% | 75.5% |
| Motion blur | 76.2% | 73.7% | 76.2% | 74.0% | 0% | 74.0% |
| Sensor noise | 51.7% | 69.3% | 78.0% | 77.4% | 0% | 77.4% |
| JPEG artifacts | 72.8% | 72.8% | 83.0% | 82.3% | 0% | 82.3% |
| Low resolution | 72.5% | 72.1% | 77.4% | 78.6% | 0% | 78.6% |
| Bad lighting | 72.1% | 69.7% | 77.1% | 74.9% | 5% | 76.1% |
