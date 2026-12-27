"""Low-quality capture simulation (training augmentation + degraded test set).

Models what cheap smartphones and rushed field captures do to an oral photo:
defocus / motion blur, sensor noise, heavy JPEG compression, low resolution,
and bad lighting (under/over-exposure, low contrast, colour cast, flash glare).
Pure PIL + numpy, so it adds no dependencies.
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageFilter

SEVERITIES = ("mild", "moderate", "severe")
# per-severity ranges: (lo, hi) sampled uniformly
_P = {
    "mild":     dict(blur=(0.6, 1.4), motion=(3, 7),   noise=(4, 10),  jpeg=(45, 70), scale=(0.45, 0.7),  gamma=(0.75, 1.35), contrast=(0.75, 0.9), cast=12, n_ops=(1, 2)),
    "moderate": dict(blur=(1.4, 2.6), motion=(7, 13),  noise=(10, 20), jpeg=(20, 45), scale=(0.25, 0.45), gamma=(0.55, 1.8),  contrast=(0.55, 0.75), cast=25, n_ops=(2, 3)),
    "severe":   dict(blur=(2.6, 4.0), motion=(13, 21), noise=(20, 34), jpeg=(6, 20),  scale=(0.12, 0.25), gamma=(0.4, 2.4),   contrast=(0.35, 0.55), cast=40, n_ops=(3, 4)),
}
OPS = ("blur", "motion", "noise", "jpeg", "lowres", "lighting")


def _u(rng, r):
    return float(rng.uniform(*r))


def _motion_kernel(length: int, angle: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    c = (length - 1) / 2
    for t in np.linspace(-c, c, length * 3):
        x, y = int(round(c + t * math.cos(angle))), int(round(c + t * math.sin(angle)))
        k[y, x] = 1
    return k / k.sum()


def _conv(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(a).permute(2, 0, 1)[:, None]  # (3,1,H,W)
    kt = torch.from_numpy(k)[None, None]
    p = k.shape[0] // 2
    return F.conv2d(F.pad(t, (p, p, p, p), mode="replicate"), kt)[:, 0].permute(1, 2, 0).numpy()


def apply_op(img: Image.Image, op: str, sev: str, rng: np.random.Generator) -> Image.Image:
    P = _P[sev]
    if op == "blur":
        return img.filter(ImageFilter.GaussianBlur(_u(rng, P["blur"])))
    if op == "motion":
        L = int(rng.integers(*P["motion"])) | 1
        a = np.asarray(img, np.float32)
        return Image.fromarray(np.clip(_conv(a, _motion_kernel(L, rng.uniform(0, math.pi))), 0, 255).astype(np.uint8))
    if op == "noise":
        a = np.asarray(img, np.float32)
        sd = _u(rng, P["noise"])
        # luminance-dependent sensor noise + a little chroma noise
        n = rng.normal(0, sd, a.shape[:2])[..., None] + rng.normal(0, sd * 0.4, a.shape)
        return Image.fromarray(np.clip(a + n * (0.6 + 0.4 * (1 - a / 255)), 0, 255).astype(np.uint8))
    if op == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(_u(rng, P["jpeg"])))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if op == "lowres":
        W, H = img.size
        s = _u(rng, P["scale"])
        small = img.resize((max(8, int(W * s)), max(8, int(H * s))), Image.BILINEAR)
        return small.resize((W, H), [Image.NEAREST, Image.BILINEAR, Image.BICUBIC][rng.integers(3)])
    if op == "lighting":
        a = np.asarray(img, np.float32) / 255
        a = a ** _u(rng, P["gamma"])                                       # under / over exposure
        c = _u(rng, P["contrast"]); a = (a - a.mean()) * c + a.mean()      # washed-out contrast
        a = a + rng.uniform(-P["cast"], P["cast"], 3) / 255                # white-balance cast
        if rng.random() < 0.35:                                            # flash glare / vignette
            H, W = a.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
            cy, cx = rng.uniform(0.2, 0.8, 2)
            g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / rng.uniform(0.01, 0.05))
            a = a + (g * rng.uniform(0.2, 0.6) if rng.random() < 0.5 else -(1 - g) * rng.uniform(0.15, 0.4))[..., None]
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    raise ValueError(op)


def degrade(img: Image.Image, sev: str, rng: np.random.Generator, ops=None) -> Image.Image:
    """Apply a random chain of degradations at the given severity. JPEG (if picked) goes last,
    as on a phone: optics/sensor/lighting first, compression at save time."""
    img = img.convert("RGB")
    if ops is None:
        k = int(rng.integers(_P[sev]["n_ops"][0], _P[sev]["n_ops"][1] + 1))
        ops = list(rng.choice(OPS, size=k, replace=False))
        if "blur" in ops and "motion" in ops:
            ops.remove("motion")
    order = {o: i for i, o in enumerate(("lighting", "blur", "motion", "lowres", "noise", "jpeg"))}
    for op in sorted(ops, key=order.get):
        img = apply_op(img, op, sev, rng)
    return img


def degrade_u8(arr: np.ndarray, sev: str, rng: np.random.Generator) -> np.ndarray:
    return np.asarray(degrade(Image.fromarray(arr), sev, rng), np.uint8)
