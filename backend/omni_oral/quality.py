"""Upload quality gate: measure, enhance, or flag low-quality oral photos.

assess(img)  -> dict of measurements + issues + 0-100 score
enhance(img) -> corrected image + list of fixes applied (only fixes the issues found)
gate(img)    -> (image to analyse, report) with status good / enhanced / poor / unusable
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# Thresholds calibrated on the synthetic clean vs. degraded sets (see train.calibrate_quality).
T = dict(
    min_side=96,          # px; below this there is too little detail to screen
    unusable_side=40,
    sharp_low=0.012,      # mean |Laplacian| (0-1 scale, 224 px)  -> blurry
    sharp_unusable=0.0012,
    noise_high=0.030,     # Immerkaer sigma (0-1 scale) -> noisy
    dark=0.22, bright=0.80,   # mean luminance
    clip_unusable=0.6,    # fraction of pixels crushed to black/white
    contrast_low=0.075,   # luminance std
    contrast_unusable=0.025,
    cast_high=0.30,       # max channel deviation from gray-world
    block_high=1.35,      # JPEG 8x8 boundary / interior gradient ratio
)


def _lum(a):
    return a @ np.array([0.299, 0.587, 0.114], np.float32)


def _work(img: Image.Image, size=224) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), np.float32) / 255


def _laplacian_abs(g):
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return np.abs(lap)


def _noise_sigma(g):
    """Immerkaer (1996) fast noise variance estimate."""
    k = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:] - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1]
         - 2 * g[1:-1, 2:] + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    H, W = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(k).sum() / (6 * (W - 2) * (H - 2)))


def _blockiness(g):
    """Ratio of gradient across 8-px block boundaries vs. inside blocks (native resolution)."""
    dx = np.abs(np.diff(g, axis=1)); dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0
    by = dy[7::8, :].mean() if dy.shape[0] > 8 else 0
    ix = np.delete(dx, np.s_[7::8], axis=1).mean(); iy = np.delete(dy, np.s_[7::8], axis=0).mean()
    return float((bx + by) / (ix + iy + 1e-6))


def assess(img: Image.Image) -> dict:
    W, H = img.size
    a = _work(img)
    g = _lum(a)
    native = np.asarray(img.convert("L"), np.float32)[:1024, :1024] / 255
    m = dict(
        width=W, height=H,
        brightness=float(g.mean()),
        contrast=float(g.std()),
        clipped=float(((g < 0.03) | (g > 0.97)).mean()),
        sharpness=float(_laplacian_abs(g).mean()),
        noise=_noise_sigma(g),
        color_cast=float(np.abs(a.reshape(-1, 3).mean(0) - g.mean()).max()),
        blockiness=_blockiness(native) if min(W, H) >= 64 else 1.0,
    )
    issues, fatal = [], []
    side = min(W, H)
    if side < T["unusable_side"]: fatal.append("resolution too low")
    elif side < T["min_side"]: issues.append("low resolution")
    if m["contrast"] < T["contrast_unusable"]: fatal.append("almost no image content (blank / covered lens)")
    elif m["contrast"] < T["contrast_low"]: issues.append("low contrast")
    if m["clipped"] > T["clip_unusable"]: fatal.append("severely over/under-exposed")
    elif m["brightness"] < T["dark"]: issues.append("too dark")
    elif m["brightness"] > T["bright"]: issues.append("overexposed")
    # noise inflates the Laplacian, so judge sharpness after discounting it
    sharp_eff = m["sharpness"] - 0.6 * m["noise"]
    m["sharpness_effective"] = float(sharp_eff)
    if sharp_eff < T["sharp_unusable"] and m["noise"] < T["noise_high"]: fatal.append("severely blurred")
    elif sharp_eff < T["sharp_low"]: issues.append("blurry")
    if m["noise"] > T["noise_high"]: issues.append("noisy")
    if m["blockiness"] > T["block_high"]: issues.append("compression artifacts")
    if m["color_cast"] > T["cast_high"]: issues.append("colour cast")

    pen = 0.0
    pen += 0.0 if side >= 224 else min(1, (224 - side) / 184) * 20
    pen += min(1, max(0, T["contrast_low"] * 1.5 - m["contrast"]) / (T["contrast_low"] * 1.5)) * 15
    pen += min(1, abs(m["brightness"] - 0.5) / 0.4) ** 2 * 15
    pen += min(1, max(0, T["sharp_low"] * 1.8 - sharp_eff) / (T["sharp_low"] * 1.8)) * 25
    pen += min(1, m["noise"] / (T["noise_high"] * 2.5)) * 12
    pen += min(1, max(0, m["blockiness"] - 1.05) / 1.0) * 8
    pen += min(1, m["color_cast"] / (T["cast_high"] * 2)) * 5
    m["score"] = int(round(max(0, 100 - pen)))
    m["issues"], m["fatal"] = issues, fatal
    return m


def enhance(img: Image.Image, q: dict | None = None) -> tuple[Image.Image, list[str]]:
    """Targeted, conservative corrections. Order: denoise -> white balance -> exposure ->
    contrast -> sharpen, so sharpening never amplifies noise or blocks."""
    q = q or assess(img)
    issues, fixes = set(q["issues"]), []
    img = img.convert("RGB")
    if min(img.size) < 224:
        s = 224 / min(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC); fixes.append("upscaled")
    if "noisy" in issues or "compression artifacts" in issues:
        img = img.filter(ImageFilter.MedianFilter(3))
        if q["noise"] > T["noise_high"] * 1.8:
            img = img.filter(ImageFilter.GaussianBlur(0.8))
        fixes.append("denoised")
    a = np.asarray(img, np.float32) / 255
    if "colour cast" in issues:
        mean = a.reshape(-1, 3).mean(0)
        a = a * (0.35 + 0.65 * mean.mean() / (mean + 1e-6)); fixes.append("white balance")
    g = _lum(np.clip(a, 0, 1)).mean()
    if "too dark" in issues or "overexposed" in issues:
        gamma = float(np.clip(np.log(0.47) / np.log(max(g, 1e-3)), 0.4, 2.5))
        a = np.clip(a, 0, 1) ** gamma; fixes.append("exposure")
    if "low contrast" in issues or "too dark" in issues or "overexposed" in issues:
        L = _lum(np.clip(a, 0, 1))
        lo, hi = np.percentile(L, 1), np.percentile(L, 99)
        if hi - lo > 0.05:
            a = (a - lo) / (hi - lo); fixes.append("contrast stretch")
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if "blurry" in issues or "low resolution" in issues:
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2)); fixes.append("sharpened")
    return img, fixes


def gate(img: Image.Image, do_enhance: bool = True) -> tuple[Image.Image, dict]:
    q = assess(img)
    fixes = []
    if q["fatal"]:
        status = "unusable"
    else:
        if q["issues"] and do_enhance:
            img, fixes = enhance(img, q)
        status = "good" if not q["issues"] else ("poor" if q["score"] < 45 else "enhanced" if fixes else "good")
    after = assess(img) if fixes else None
    msg = {
        "good": "Image quality is adequate.",
        "enhanced": "Low-quality capture was auto-corrected before analysis.",
        "poor": "Image quality is poor. Result is low-confidence; retake if possible.",
        "unusable": "Image is unusable for screening. Please retake the photo.",
    }[status]
    return img, dict(status=status, score=q["score"], score_after=after["score"] if after else q["score"],
                     issues=q["fatal"] + q["issues"], fixes=fixes, message=msg,
                     measures={k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()
                               if k not in ("issues", "fatal", "score")})
