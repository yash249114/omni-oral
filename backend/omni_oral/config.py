"""Central configuration for the OMNI-Oral pipeline.

Hyper-parameters follow Devindi et al., "Multimodal Deep CNN Pipeline for
AI-Assisted Early Detection of Oral Cancer", IEEE Access 2024 (the project plan).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
import os
# OMNI_ARTIFACTS picks which trained model the API serves (e.g. artifacts_real for the real-data model)
ARTIFACTS_DIR = Path(os.environ.get("OMNI_ARTIFACTS") or ROOT / "artifacts")

IMG_SIZE = 224            # classifier input (paper: 224x224)
SEG_SIZE = 128            # U-Net working resolution (upsampled back to 224); raise to 224 on a GPU
CLASSES = ["Benign", "OPMD"]   # OPMD = oral potentially malignant disorder (+ OCA merged, as in the paper)

# ImageNet normalisation used by the timm backbones
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Block 1 — U-Net (paper: 50 epochs, batch 64, Adam lr 1e-3)
UNET_EPOCHS = 10
UNET_BATCH = 16
UNET_LR = 1e-3

# Block 2 — image encoder (paper's best: MobileNetV3-Large) -> 128-d
ENCODER_NAME = "mobilenetv3_large_100"
IMG_FEAT_DIM = 128

# Block 3 — XGBoost DART extractor -> 2 features -> FC -> 32-d
META_FEAT_DIM = 32

# Block 4 — fusion classifier (paper: 200 epochs, batch 64, AdamW lr 1e-3, wd 1e-4)
CLS_EPOCHS = 200
CLS_BATCH = 64
CLS_LR = 1e-3
CLS_WD = 1e-4

# Late-fusion ablation weights (paper: 0.8 image / 0.2 metadata)
LATE_FUSION_W_IMG = 0.8

SEED = 42
