# OMNI-Oral

Multimodal AI screening for oral potentially malignant disorders (OPMD). A working MVP of the
pipeline in *Devindi et al., "Multimodal Deep Convolutional Neural Network Pipeline for AI-Assisted
Early Detection of Oral Cancer", IEEE Access 12, 2024*. It ships with a 3D, animated web studio.

> Research prototype. Not a medical device. Predictions must be confirmed clinically and by biopsy.

## What's implemented

| Paper block | Implementation | File |
|---|---|---|
| 1 · Oral-cavity segmentation | Trimmed U-Net (padded convs + BN), BCE loss, Dice monitored | `backend/omni_oral/models.py` (`UNet`) |
| 2 · Image encoder | ImageNet-pretrained **MobileNetV3-Large** (timm), frozen, then Linear → 128-d | `build_backbone`, `FusionHead.img_proj` |
| 3 · Metadata extractor | 9-d encoding (min-max age + one-hot sex/smoking/alcohol/betel) → **XGBoost DART** (forest norm, weighted sampling, rate_drop 0.3, skip_drop 0.2, subsample 0.6) → 2 features → FC+ReLU → 32-d | `XGBMetaExtractor`, `data.encode_meta` |
| 4 · Multimodal classifier | Early fusion 128+32 → GELU MLP → sigmoid, **class-weighted BCE** (w_c = N / K·n_c), AdamW lr 1e-3 wd 1e-4 | `FusionHead`, `train.train_head` |
| Evaluation | Accuracy, macro precision/recall/F1, MCC, ROC-AUC, confusion matrix; patient-level 60/20/20 split | `metrics.py`, `data.patient_split` |
| Ablations | image-only (raw), image-only (U-Net ROI), metadata-only, late fusion 0.8/0.2, early fusion | `train.py` |
| Low-quality robustness (extra) | Degradation augmentation (blur, motion blur, noise, JPEG, low-res, bad lighting at 3 severities) for U-Net + classifier; upload quality gate that scores, auto-corrects or rejects photos; degraded test-set benchmark | `degrade.py`, `quality.py`, `robustness.py` |
| Explainability (extra) | Grad-CAM on the encoder, SHAP contributions from XGBoost, per-modality probe | `inference.py` |

API (FastAPI): `POST /api/predict` (image + age, sex, smoking, alcohol, betel, optional `toluidine_blue`,
`salivary_biomarker`; returns calibrated probability, ensemble spread, decision `refer` / `routine` /
`indeterminate`, Grad-CAM, attention and lesion-focus images), `GET /api/metrics`, `GET /api/samples`, `GET /api/health`.

Frontend (React + Vite + Tailwind v4): React Three Fiber hero (distorted bio-orb, particle helix,
orbiting glass satellites, bloom), a live 3D rendering of the four blocks that lights up stage by stage
during analysis, Framer Motion reveals, split-text and magnetic buttons, an animated risk gauge,
Grad-CAM/segmentation viewer, SHAP bars, ROC and training curves, and an ablation chart.

## Low-quality images

Field photos are often blurred, noisy, compressed, tiny or badly lit. Three things handle that:

1. **Training augmentation** (`omni_oral/degrade.py`). Every training image gets 3 degraded copies
   (random chain of 1-4 ops at mild / moderate / severe strength), val gets 1. The U-Net samples
   clean or degraded variants on the fly; the classifier trains on all of them. `--aug-copies 0`
   turns it off.
2. **Upload quality gate** (`omni_oral/quality.py`, runs before Block 1). Measures resolution,
   exposure, contrast, sharpness, noise (Immerkaer), JPEG blockiness and colour cast, gives a
   0-100 score, then:
   * `good`: analysed as is
   * `enhanced`: fixable issues are corrected (upscale, denoise, exposure/gamma, contrast stretch,
     unsharp mask) and the image is analysed
   * `poor`: analysed but marked low-confidence (also set when the U-Net finds no oral cavity)
   * `unusable`: the API returns HTTP 422 asking for a retake (blank / covered lens, crushed
     exposure, extreme blur, < 40 px)
   The result is returned as `quality` in `/api/predict` and shown as a chip on the image viewer.
3. **Degraded test-set benchmark** (`omni_oral/robustness.py`). Runs automatically at the end of
   training (or `python -m omni_oral.robustness`) and compares the original clean-trained model
   (`artifacts/baseline_clean/`) with the robust one, with and without the gate. Output:
   `artifacts/robustness_report.md` and `metrics.json["robustness"]`.


## v3: multi-encoder, conformal, explainable (December 2026)

`python -m omni_oral.advanced --data data/real --out artifacts_real` (called by `train-real.ps1`, about
35 min on CPU) builds the served real-data model:

| Feature | What it does | File |
|---|---|---|
| Leakage audit | 256-bit perceptual hash of every photo; near-duplicates under different patient ids are merged into one group before the split. Found 25 pairs, 15 of which straddled train/val/test in the earlier split | `data.dedup_groups`, `data.leak_free_split` |
| Stronger encoders | MobileNetV3-L (paper), ConvNeXt-T (ImageNet-22k) and DINOv2 ViT-S/14 (self-supervised), all frozen; every combination compared, **chosen on validation only**. Served: ConvNeXt-T + DINOv2 | `advanced.py` |
| Test-time augmentation | Each encoder reads the photo and its mirror image; training also uses flipped and degraded copies | `advanced.py`, `inference.py` |
| Ensemble | 5 patient-bootstrap heads per encoder (10 served); loss chosen on validation (focal) | `advanced.py` |
| Conformal prediction | Class-conditional (Mondrian) split conformal at 90 %, calibrated on validation; a two-class set makes the decision *indeterminate, refer* | `advanced.conformal_fit`, `inference.py` |
| Explanations | Grad-CAM averaged over encoders (ViT tokens included), occlusion sensitivity of the whole ensemble, attention head, SHAP; pointing game against expert lesion masks in the test report | `inference.py`, `report.py` |
| PDF report | `POST /api/report` renders the result the browser already holds (no server-side storage) | `pdf_report.py`, `app.py` |
| Case history | Last 40 cases in the browser's IndexedDB; reopen, delete, export PDF | `frontend/src/lib/history.ts`, `History.tsx` |

Results on the held-out test patients (287 photos): see `backend/artifacts_real/test_report.md`. In short,
ensemble AUC 0.961 (95 % CI 0.934–0.982), MCC 0.824 (0.745–0.892), vs MCC 0.794 for the paper's encoder
on the same split; conformal coverage 92.3 % (OPMD 90.2 %); 5-fold grouped CV MCC 0.842 ± 0.043.

**Read these with the caveats.** Within OralTriD alone (OPMD vs benign ulcer) out-of-fold AUC is 0.923.
Holding out a whole source drops AUC to 0.77 (CODE) and 0.38 (OralTriD): source and label are
confounded. Grad-CAM shows the model sometimes looks at the yellow cheek retractor in OralTriD photos.
Only the CODE source has 16 OPMD photos, so sensitivity on CODE-like photos is not measurable yet.

**Data the user must supply to go further:** the paper authors' dataset (Zenodo 10664056, access on
request), BMIOCD (manual Mendeley download), and ideally photos from new clinics that contain both
benign and OPMD cases, without instruments in frame, with biopsy-confirmed labels.

## Paper limitations: what is fixed and what is not

Devindi et al. list their limitations in Sec. III-C. Each one, and what this repo does about it:

| Paper limitation | What the code does | Status |
|---|---|---|
| Small dataset, results may not generalise | Patient-grouped 5-fold cross-validation over all patients, patient-cluster bootstrap 95 % CIs on every test metric, 7-model bagged ensemble (`reliability.py`) | Mitigated: variance is measured and reduced, but only more real data fixes it |
| Single population / single source | Unseen **site B** cohort with a different camera, skin-tone mix, lesion size and age/betel prevalence, never used for training, calibration or thresholds (`external.py`). Real data: optional `site` column, `--holdout-site X` for leave-one-site-out testing, CV adds leave-one-site-out folds | Mitigated: site B is simulated |
| Class imbalance; extensive augmentation underperformed weighted loss | Head-to-head comparison of plain BCE, the paper's weighted BCE, class-weighted focal loss, class-balanced sampling and feature-space SMOTE; the winner on **validation** MCC trains the ensemble | Fixed (chosen per dataset) |
| GAN-based synthetic data proposed | Feature-space SMOTE (synthetic minority embeddings) plus the procedural generator. No GAN: training one needs a real image corpus | Mitigated |
| Add toluidine-blue / salivary-biomarker results | Two optional metadata inputs, missing values passed as NaN to XGBoost DART (native missing-value routing), with/without ablation, optional UI fields | Fixed in code; on the bundled data the markers are simulated |
| Lesion localisation, attention | Gated-attention pooling head over the 7×7 encoder map (`AttentionFusionHead`), Grad-CAM lesion box in the UI, both scored with the pointing game on site-B lesion masks | Mitigated: weakly supervised; a detector needs lesion boxes |
| (implicit) single-point probabilities | Temperature scaling (ECE before/after), screening threshold at ≥ 90 % validation sensitivity, ensemble-disagreement band that returns **indeterminate → refer** | Fixed |
| Clinical validation pending | `python -m omni_oral.dataset <dir>` checks a real dataset; `python -m omni_oral.external --data <dir>` scores the frozen model on any labelled cohort | Needs real patients |

All results of these steps are written to `artifacts/metrics.json` (`reliability`, `cross_validation`,
`external`, `clinical_markers`, `attention`) and shown in the Performance section of the UI.

**None of this establishes clinical accuracy.** The bundled data are procedurally generated; real
images from several clinics, ideally with lesion annotations and biopsy-confirmed labels, are still
required.

### Real datasets

`load_table` accepts `metadata.csv` / `labels.csv` / `data.csv` with common column aliases
(`gender`, `tobacco`, `betel_quid`, `diagnosis`, `class`, `subject_id`, `hospital`, ...), label strings
(`benign`, `normal`, `opmd`, `oca`, `leukoplakia`, `osmf`, ...), empty/unknown metadata, and with no CSV a
class-per-folder layout (`benign/`, `opmd/`). Patients with mixed labels never straddle splits.

```powershell
cd backend
.\.venv\Scripts\python -m omni_oral.dataset data\real          # what the loader understood, duplicates, balance
.\.venv\Scripts\python -m omni_oral.train --data data\real     # add --holdout-site B for site-level testing
.\.venv\Scripts\python -m omni_oral.external --data data\other # score an external cohort
```

## Delivery guide

| Task | Command (PowerShell, repo root) |
|---|---|
| First-time setup (env, synthetic model, UI build) | `.\setup.ps1` |
| Serve the synthetic-data model | `.\run.ps1` then open http://localhost:8010 |
| Rebuild the real-data model from the public datasets | `.\train-real.ps1` |
| Serve the real-data model | `.\run-real.ps1` then open http://localhost:8010 |
| Run the automated tests | `.\test.ps1` |
| Test report for any model | `cd backend; .\.venv\Scripts\python -m omni_oral.report --artifacts artifacts_real --data data\real` |

Trained models live in `backend/artifacts` (synthetic) and `backend/artifacts_real` (real photos). Each
folder has `metrics.json` (shown in the UI) and, after `omni_oral.report`, `test_report.md`.

### Real public datasets used

| Dataset | Images used | Labels | Metadata | Licence |
|---|---|---|---|---|
| [OralTriD](https://doi.org/10.5281/zenodo.15702341) | 808 | leukoplakia + lichen planus → OPMD, benign ulcer → benign | none | CC BY 4.0 |
| [CODE v5](https://doi.org/10.6084/m9.figshare.30550889.v5) | 575 (1 normal photo per person + all variation / OPMD / cancer) | normal, variation of normal → benign; OPMD, oral cancer → OPMD | age, sex, smoking, alcohol, areca / smokeless tobacco | not stated: local research use only |
| [BMIOCD](https://doi.org/10.17632/x4rkbb9zbk.1) | not yet | cancer vs non-cancer | none | CC BY 4.0 (download manually: Mendeley blocks scripts) |
| [Paper's own dataset](https://zenodo.org/records/10664056) | not yet | healthy / benign / OPMD / OCA, cavity + lesion masks | all five fields | CC BY-NC-ND, access on request |

Downloads go to `backend/data/downloads/`; `omni_oral/importers.py` converts them (downscaled to 640 px,
near-duplicate photos grouped under one patient id). Real photos have no cavity masks, so Block 1 is
switched off for the real model and the whole photo is the ROI.

**Multi-source caution.** With two sources whose class mix differs (OralTriD mostly OPMD, CODE mostly
healthy), a model can learn the source instead of the lesion. Training therefore turns on site × label
balanced sampling and metadata dropout automatically when there is more than one source, and the
report shows leave-one-site-out results. Those cross-source numbers, not the in-distribution ones,
are the honest estimate for a new clinic.

## Data

The paper's dataset (2,271 annotated smartphone images with 5 metadata fields) isn't bundled. So
the pipeline runs out of the box, `omni_oral/synth.py` **procedurally generates** a dataset with the
same structure: smartphone-style mouth photos in arbitrary orientation, with gloves and tools as
clutter, lighting variation, cavity masks, metadata-driven risk, and several images per patient. The
metrics you see after training **validate the pipeline, not clinical accuracy**.

To train on real data, put it in `backend/data/real/` with a `metadata.csv`:

```
image,mask,patient_id,age,sex,smoking,alcohol,betel,label
images/0001.jpg,masks/0001.png,P001,54,Male,Yes,No,Yes,1
```

`label`: 0 = benign, 1 = OPMD/OCA. `mask` is optional (a binary cavity mask for the U-Net). Then run:

```powershell
cd backend; .\.venv\Scripts\python -m omni_oral.train --data data\real
```

To retrain only the fusion heads (seconds) after changing Block 3/4 code, add `--reuse`. This
reuses the trained U-Net and the cached encoder features in `artifacts/feature_cache.pt`.

## Run it (Windows)

Requirements: Python 3.11+ and Node 20+.

```powershell
.\setup.ps1     # venv + deps, generates data, trains (~10-15 min on CPU), builds UI
.\run.ps1       # http://localhost:8010  (API + UI in one process)
```

For frontend development with hot reload, run `.\run.ps1` in one terminal and
`cd frontend; npm run dev` in another, then open http://localhost:5173 (it proxies `/api` to :8010).

## Layout

```
backend/
  app.py                 FastAPI server (also serves frontend/dist)
  omni_oral/
    config.py            hyper-parameters (paper values noted)
    synth.py             synthetic dataset generator
    data.py              metadata encoding, patient split, ROI extraction
    models.py            U-Net, encoder, XGBoost extractor, fusion head, weighted BCE
    train.py             staged training + ablations -> artifacts/
    inference.py         prediction + Grad-CAM + SHAP
  artifacts/             unet.pt, fusion_head.pt, xgb_meta.json, metrics.json, samples/
frontend/src/
  three/                 HeroScene, PipelineScene (React Three Fiber)
  components/            Sections, Studio, Results, Performance, ui primitives
```

## Deviations from the paper (CPU-friendly defaults)

- U-Net trains for 10 epochs at 128 px (paper: 50 epochs at 224). Change `SEG_SIZE` and `UNET_EPOCHS` in `config.py` if you have a GPU.
- The encoder is frozen and its pooled features are cached, so the head trains in seconds. This
  matches the paper's statement that the Block-2 linear layer and Blocks 3–4 are trained.
- Block 3's "2 significant features" are the XGBoost class probabilities (stacking).
