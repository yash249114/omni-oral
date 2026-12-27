"""The four blocks of the early-fusion multimodal pipeline (paper Fig. 3)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ENCODER_NAME, IMG_FEAT_DIM, META_FEAT_DIM


# ---------------------------------------------------------------- Block 1
class _DoubleConv(nn.Sequential):
    """Two padded 3x3 convs, each followed by BatchNorm + ReLU (paper's modification)."""

    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Trimmed U-Net: padded convs, BN, channels double per down-step, 3 levels (fewer params)."""

    def __init__(self, base: int = 16, out_ch: int = 1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.d1, self.d2, self.d3 = _DoubleConv(3, c[0]), _DoubleConv(c[0], c[1]), _DoubleConv(c[1], c[2])
        self.bott = _DoubleConv(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.u3, self.c3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), _DoubleConv(c[3], c[2])
        self.u2, self.c2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), _DoubleConv(c[2], c[1])
        self.u1, self.c1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), _DoubleConv(c[1], c[0])
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        b = self.bott(self.pool(x3))
        y = self.c3(torch.cat([self.u3(b), x3], 1))
        y = self.c2(torch.cat([self.u2(y), x2], 1))
        y = self.c1(torch.cat([self.u1(y), x1], 1))
        return self.head(y)  # logits


class NoSegmentation(nn.Module):
    """Stand-in for Block 1 when the dataset has no cavity masks: the whole frame is the ROI.
    (Training a U-Net on all-ones masks would learn nothing; borrowing the synthetic-data U-Net
    would crop real photos wrongly.)"""

    def forward(self, x):
        return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), 10.0)


def load_segmenter(artifacts):
    import json
    from pathlib import Path
    f = Path(artifacts) / "segmentation.json"
    if f.exists() and not json.loads(f.read_text()).get("enabled", True):
        return NoSegmentation().eval()
    net = UNet(); net.load_state_dict(torch.load(Path(artifacts) / "unet.pt", map_location="cpu")); return net.eval()


def dice_coef(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = (torch.sigmoid(logits) > 0.5).float()
    inter = (p * target).sum((1, 2, 3))
    return ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


# ---------------------------------------------------------------- Block 2
def build_backbone(pretrained: bool = True):
    """ImageNet-pretrained timm encoder used as a frozen feature extractor."""
    import timm
    used_pretrained = pretrained
    try:
        m = timm.create_model(ENCODER_NAME, pretrained=pretrained, num_classes=0)
    except Exception as e:  # offline fallback
        print(f"[warn] could not load pretrained {ENCODER_NAME} ({e}); using random init")
        m = timm.create_model(ENCODER_NAME, pretrained=False, num_classes=0)
        used_pretrained = False
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, used_pretrained


# ---------------------------------------------------------------- Block 3
class XGBMetaExtractor:
    """Pre-trained XGBoost (DART booster) that maps the 9-d metadata vector to 2 features
    (benign / OPMD class scores) — the 'model stacking' half of Block 3."""

    def __init__(self):
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        from xgboost import XGBClassifier
        # paper: DART, forest normalisation, weighted sampling, rate_drop 0.3, skip_drop 0.2, subsample 0.6
        self.model = XGBClassifier(
            booster="dart", normalize_type="forest", sample_type="weighted", rate_drop=0.3, skip_drop=0.2,
            subsample=0.6, n_estimators=120, max_depth=3, learning_rate=0.1, eval_metric="logloss",
            scale_pos_weight=float((y == 0).sum() / max((y == 1).sum(), 1)), random_state=0,
        )
        self.model.fit(X, y)
        return self

    def _fit_cols(self, X):
        n = self.model.get_booster().num_features()  # older artifacts were trained on the 9-d vector
        return X[:, :n]

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._fit_cols(X)).astype(np.float32)  # (N, 2)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Per-feature SHAP contributions (last column = bias)."""
        import xgboost as xgb
        return self.model.get_booster().predict(xgb.DMatrix(self._fit_cols(X), missing=np.nan), pred_contribs=True)


# ---------------------------------------------------------------- Blocks 2-proj, 3-FC, 4
class FusionHead(nn.Module):
    """Linear projection of image features (->128), FC of XGB features (2->32, ReLU),
    then GELU MLP over the concatenated 160-d vector -> sigmoid P(OPMD)."""

    def __init__(self, backbone_dim: int, img_dim: int = IMG_FEAT_DIM, meta_dim: int = META_FEAT_DIM,
                 use_img: bool = True, use_meta: bool = True):
        super().__init__()
        self.use_img, self.use_meta = use_img, use_meta
        self.img_proj = nn.Linear(backbone_dim, img_dim)
        self.meta_fc = nn.Sequential(nn.Linear(2, meta_dim), nn.ReLU())
        d = img_dim * use_img + meta_dim * use_meta
        self.cls = nn.Sequential(
            nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 16), nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, img_feat, meta_feat):
        parts = []
        if self.use_img:
            parts.append(self.img_proj(img_feat))
        if self.use_meta:
            parts.append(self.meta_fc(meta_feat))
        return self.cls(torch.cat(parts, 1)).squeeze(1)  # logit


def weighted_bce(logits, y, w_pos, w_neg):
    w = torch.where(y > 0.5, torch.full_like(y, w_pos), torch.full_like(y, w_neg))
    return F.binary_cross_entropy_with_logits(logits, y, weight=w)


def focal_bce(logits, y, w_pos, w_neg, gamma: float = 2.0):
    """Class-weighted focal loss (Lin et al. 2017): down-weights easy examples so the head spends
    its capacity on the hard, look-alike lesions; alpha = the paper's eq. (1) class weights."""
    p = torch.sigmoid(logits)
    pt = torch.where(y > 0.5, p, 1 - p)
    w = torch.where(y > 0.5, torch.full_like(y, w_pos), torch.full_like(y, w_neg))
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (w * (1 - pt).pow(gamma) * ce).mean()


class AttentionFusionHead(nn.Module):
    """Paper Sec. III-C future work: 'employing attention mechanisms to analyze any lesions present'.
    Replaces global average pooling of the encoder's 7x7 feature map with gated attention pooling
    (Ilse et al. 2018). The attention weights double as a weakly-supervised lesion-localisation map,
    learnt from image-level labels only."""

    def __init__(self, fmap_ch: int, img_dim: int = IMG_FEAT_DIM, meta_dim: int = META_FEAT_DIM, att_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(fmap_ch, img_dim, 1), nn.GELU())
        self.att_v = nn.Conv2d(img_dim, att_dim, 1)
        self.att_u = nn.Conv2d(img_dim, att_dim, 1)
        self.att_w = nn.Conv2d(att_dim, 1, 1)
        self.meta_fc = nn.Sequential(nn.Linear(2, meta_dim), nn.ReLU())
        self.cls = nn.Sequential(nn.Linear(img_dim + meta_dim, 64), nn.GELU(), nn.Dropout(0.3),
                                 nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1))

    def attention(self, fmap):
        h = self.proj(fmap)                                                   # (B,128,7,7)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))  # (B,1,7,7)
        a = torch.softmax(a.flatten(1), 1).view_as(a)
        return h, a

    def forward(self, fmap, meta_feat, return_att: bool = False):
        h, a = self.attention(fmap)
        pooled = (h * a).sum((2, 3))
        out = self.cls(torch.cat([pooled, self.meta_fc(meta_feat)], 1)).squeeze(1)
        return (out, a) if return_att else out
