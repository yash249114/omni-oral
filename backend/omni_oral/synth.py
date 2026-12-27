"""Procedural "smartphone oral-cavity photo" generator.

The real dataset used in the plan (2,271 annotated smartphone images with
cavity-boundary annotations + 5 metadata fields, Piyarathne et al.) is not
bundled with this repo. So that the whole pipeline trains and runs end-to-end
out of the box, this module synthesises a dataset with the *same structure*:

  * RGB photo of an open mouth, arbitrary orientation, background clutter
    (clinician glove, dental tools, skin/face), lighting variation
  * ground-truth oral-cavity mask (for the U-Net)
  * patient metadata: age, sex, smoking, alcohol, betel-quid chewing
  * label Benign / OPMD, several images per patient

Labels are driven by a latent risk that depends on the metadata (as in real
epidemiology: betel quid, tobacco, alcohol, age), and lesion appearance is a
noisy function of the label, so neither modality alone is perfect — which is
exactly the regime where the paper's early-fusion design pays off.

Drop the real dataset into data/real/ with the same CSV schema to train on it.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import DATA_DIR, IMG_SIZE, SEED

SKIN_TONES = [(224, 172, 140), (198, 134, 96), (160, 106, 72), (120, 78, 52), (236, 192, 160), (141, 85, 60)]


def _blob(rng, cx, cy, r, jag=0.35, n=18):
    """Irregular closed polygon around (cx, cy)."""
    angles = np.sort(rng.uniform(0, 2 * math.pi, n))
    radii = r * (1 + rng.uniform(-jag, jag, n))
    return [(cx + rr * math.cos(a), cy + rr * math.sin(a)) for a, rr in zip(angles, radii)]


def _rot(pts, cx, cy, th):
    c, s = math.cos(th), math.sin(th)
    return [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in pts]


def _ellipse_pts(cx, cy, ax, ay, n=64):
    return [(cx + ax * math.cos(t), cy + ay * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


# A second, deliberately different "clinic" for external-style validation (paper limitation:
# single-population, single-source data). Different camera (warm white balance, softer optics,
# stronger vignetting, more sensor noise), darker skin-tone mix, smaller lesions, older patients
# with more betel-quid use. The label mechanism is unchanged, so this is covariate shift.
DOMAINS = {
    "A": dict(skin_p=None, wb=(1.0, 1.0, 1.0), blur=(0.8, 2.2), vignette=(0.15, 0.5), noise=(2, 7),
              lesion_scale=1.0, age_mu=52, betel_p=0.40),
    "B": dict(skin_p=[0.05, 0.2, 0.3, 0.3, 0.05, 0.1], wb=(1.12, 1.0, 0.84), blur=(1.6, 3.0), vignette=(0.4, 0.75),
              noise=(5, 11), lesion_scale=0.8, age_mu=60, betel_p=0.55),
}


def render_case(rng: np.random.Generator, label: int, size: int = IMG_SIZE, domain: str = "A", return_lesion: bool = False):
    """Return (rgb PIL image, mask PIL 'L' image, lesion_kind str[, lesion mask PIL 'L'])."""
    D = DOMAINS[domain]
    S = size * 2  # supersample, then downscale for anti-aliasing
    skin = np.array(SKIN_TONES[rng.choice(len(SKIN_TONES), p=D["skin_p"])], dtype=np.float32)

    # --- background: skin with a lighting gradient + noise
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    g_ang = rng.uniform(0, 2 * math.pi)
    grad = (np.cos(g_ang) * (xx - 0.5) + np.sin(g_ang) * (yy - 0.5)) * rng.uniform(40, 90)
    bg = skin[None, None, :] + grad[..., None] + rng.normal(0, 6, (S, S, 1))
    img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)

    # --- oral cavity geometry (any orientation)
    cx, cy = S * rng.uniform(0.38, 0.62), S * rng.uniform(0.38, 0.62)
    ax, ay = S * rng.uniform(0.24, 0.36), S * rng.uniform(0.16, 0.27)
    th = rng.uniform(-math.pi, math.pi) if rng.random() < 0.35 else rng.uniform(-0.4, 0.4)

    # lips
    lip_col = tuple(int(c) for c in np.clip(skin * np.array([0.95, 0.62, 0.62]) + rng.normal(0, 8, 3), 0, 255))
    d.polygon(_rot(_ellipse_pts(cx, cy, ax * 1.16, ay * 1.28), cx, cy, th), fill=lip_col)

    # cavity interior (dark red) — this region is the segmentation target
    cav = _rot(_ellipse_pts(cx, cy, ax, ay), cx, cy, th)
    cav_col = tuple(int(c) for c in np.clip(np.array([150, 45, 55]) + rng.normal(0, 14, 3), 0, 255))
    d.polygon(cav, fill=cav_col)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).polygon(cav, fill=255)

    # mucosa / tongue
    muc_col = np.clip(np.array([214, 112, 118]) + rng.normal(0, 12, 3), 0, 255)
    tongue = _rot(_ellipse_pts(cx, cy + ay * 0.25, ax * 0.72, ay * 0.62), cx, cy, th)
    d.polygon(tongue, fill=tuple(int(c) for c in muc_col))
    # teeth band (upper)
    for k in range(int(rng.integers(5, 9))):
        t = -0.75 + 1.5 * k / 8
        tx, ty = cx + ax * 0.8 * math.sin(t), cy - ay * 0.78 * math.cos(t)
        tooth = _rot([(tx - S * 0.022, ty - S * 0.03), (tx + S * 0.022, ty - S * 0.03),
                      (tx + S * 0.02, ty + S * 0.035), (tx - S * 0.02, ty + S * 0.035)], cx, cy, th)
        tc = int(rng.uniform(215, 248))
        d.polygon(tooth, fill=(tc, tc, int(tc * 0.92)))

    # --- lesion
    lx = cx + rng.uniform(-0.45, 0.45) * ax
    ly = cy + rng.uniform(-0.1, 0.45) * ay
    lx, ly = _rot([(lx, ly)], cx, cy, th)[0]
    lr = S * rng.uniform(0.035, 0.09) * D["lesion_scale"]
    kind = "none"
    lesion_img = Image.new("L", (S, S), 0)
    pre = img.copy()
    # Real OPMD vs benign lesions are often visually indistinguishable (even for dentists, per the
    # paper). Model that: ~15% of cases present with a look-alike from the other class.
    look = label if rng.random() > 0.15 else 1 - label
    if look == 1:
        # OPMD: leukoplakia (white), erythroplakia (red), speckled, or subtle
        kind = rng.choice(["leukoplakia", "erythroplakia", "speckled", "subtle"], p=[0.38, 0.22, 0.22, 0.18])
    else:
        kind = rng.choice(["ulcer", "fibroma", "none", "keratosis"], p=[0.32, 0.22, 0.30, 0.16])

    if kind == "leukoplakia":
        c = int(rng.uniform(215, 245))
        d.polygon(_blob(rng, lx, ly, lr * 1.3, 0.45, 24), fill=(c, c - 8, c - 14))
    elif kind == "erythroplakia":
        d.polygon(_blob(rng, lx, ly, lr * 1.2, 0.45, 24), fill=(int(rng.uniform(170, 200)), 22, 32))
    elif kind == "speckled":
        d.polygon(_blob(rng, lx, ly, lr * 1.3, 0.4, 22), fill=(190, 40, 48))
        for _ in range(int(rng.integers(8, 18))):
            sx, sy = lx + rng.normal(0, lr * 0.55), ly + rng.normal(0, lr * 0.55)
            sr = lr * rng.uniform(0.08, 0.2)
            d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(236, 230, 222))
    elif kind == "subtle":
        c = muc_col + np.array([22, 30, 26])
        d.polygon(_blob(rng, lx, ly, lr, 0.5, 20), fill=tuple(int(v) for v in np.clip(c, 0, 255)))
    elif kind == "ulcer":  # traumatic ulcer: round yellow base with red halo
        d.ellipse([lx - lr, ly - lr, lx + lr, ly + lr], fill=(205, 60, 60))
        r2 = lr * 0.68
        d.ellipse([lx - r2, ly - r2, lx + r2, ly + r2], fill=(226, 206, 140))
    elif kind == "fibroma":  # smooth pink nodule
        d.ellipse([lx - lr, ly - lr * 0.8, lx + lr, ly + lr * 0.8], fill=tuple(int(v) for v in np.clip(muc_col + 18, 0, 255)))
    elif kind == "keratosis":  # frictional keratosis — benign look-alike of leukoplakia
        c = int(rng.uniform(205, 232))
        d.ellipse([lx - lr, ly - lr * 0.5, lx + lr, ly + lr * 0.5], fill=(c, c - 10, c - 16))

    # lesion ground truth (for weakly-supervised localisation scoring): pixels the lesion changed
    diff = np.abs(np.asarray(img, np.int16) - np.asarray(pre, np.int16)).sum(-1) > 12
    lesion_img = Image.fromarray((diff * 255).astype(np.uint8))

    # --- clutter: glove fingers, dental mirror/tool
    if rng.random() < 0.6:
        gcol = (int(rng.uniform(150, 200)), int(rng.uniform(180, 220)), int(rng.uniform(220, 250))) if rng.random() < 0.6 else (238, 238, 232)
        gx, gy = S * rng.choice([0.08, 0.92]), S * rng.uniform(0.2, 0.8)
        for k in range(int(rng.integers(1, 3))):
            d.ellipse([gx - S * 0.09, gy - S * 0.05 + k * S * 0.11, gx + S * 0.09, gy + S * 0.06 + k * S * 0.11], fill=gcol)
    if rng.random() < 0.5:
        a = rng.uniform(0, math.pi)
        x0, y0 = S * rng.uniform(0, 1), S * rng.choice([0.02, 0.98])
        x1, y1 = x0 + math.cos(a) * S * 0.5, y0 + math.sin(a) * S * 0.5 * (1 if y0 < S / 2 else -1)
        tc = int(rng.uniform(140, 200))
        d.line([(x0, y0), (x1, y1)], fill=(tc, tc, tc + 8), width=int(S * 0.018))

    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(*D["blur"])))
    img = img.resize((size, size), Image.BILINEAR)
    mask = mask.resize((size, size), Image.NEAREST)
    lesion_img = lesion_img.resize((size, size), Image.NEAREST)

    # --- photometric variation (lighting, white balance, sensor noise)
    arr = np.asarray(img).astype(np.float32)
    arr = arr * rng.uniform(0.75, 1.2) * rng.uniform(0.92, 1.08, 3)[None, None, :] * np.array(D["wb"])[None, None, :]
    vy, vx = np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5
    arr *= (1 - rng.uniform(*D["vignette"]) * (vx ** 2 + vy ** 2))[..., None]
    arr += rng.normal(0, rng.uniform(*D["noise"]), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if return_lesion:
        return img, mask, str(kind), lesion_img
    return img, mask, str(kind)


def sample_patient(rng: np.random.Generator, domain: str = "A"):
    D = DOMAINS[domain]
    age = int(np.clip(rng.normal(D["age_mu"], 14), 18, 90))
    sex = "Male" if rng.random() < 0.62 else "Female"
    smoking = "Yes" if rng.random() < (0.42 if sex == "Male" else 0.08) else "No"
    alcohol = "Yes" if rng.random() < (0.45 if sex == "Male" else 0.07) else "No"
    betel = "Yes" if rng.random() < D["betel_p"] else "No"
    logit = (-0.05 + 0.03 * (age - 50) + 1.2 * (smoking == "Yes") + 0.55 * (alcohol == "Yes")
             + 1.6 * (betel == "Yes") + 0.25 * (sex == "Male") + rng.normal(0, 0.9))
    label = int(rng.random() < 1 / (1 + math.exp(-logit)))
    return dict(age=age, sex=sex, smoking=smoking, alcohol=alcohol, betel=betel, label=label)


def clinical_markers(rng: np.random.Generator, label: int):
    """Optional adjunct tests, simulated with literature-like accuracy and realistic missingness:
    toluidine-blue vital staining (sens ~0.85 / spec ~0.75 for OPMD, done in ~40% of patients) and a
    salivary biomarker (e.g. IL-8, log-normal, heavy class overlap; measured in ~25%)."""
    tb = ""
    if rng.random() < 0.40:
        tb = "Positive" if rng.random() < (0.85 if label else 0.25) else "Negative"
    bio = ""
    if rng.random() < 0.25:
        bio = f"{float(np.exp(rng.normal(6.0 + 0.55 * label, 0.6))):.0f}"
    return tb, bio


def generate(n_patients: int = 900, out_dir: Path | None = None, seed: int = SEED, domain: str = "A",
             lesion_masks: bool = False, prefix: str = "P") -> Path:
    out_dir = Path(out_dir or DATA_DIR / "synthetic")
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    if lesion_masks:
        (out_dir / "lesions").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    mrng = np.random.default_rng(seed + 1000)  # separate stream: adding markers leaves images unchanged
    rows = []
    idx = 0
    for pid in range(n_patients):
        p = sample_patient(rng, domain)
        tb, bio = clinical_markers(mrng, p["label"])
        for _ in range(int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))):
            img, mask, kind, les = render_case(rng, p["label"], domain=domain, return_lesion=True)
            name = f"img_{idx:05d}.png"
            img.save(out_dir / "images" / name)
            mask.save(out_dir / "masks" / name)
            row = dict(image=f"images/{name}", mask=f"masks/{name}", patient_id=f"{prefix}{pid:04d}", site=domain,
                       age=p["age"], sex=p["sex"], smoking=p["smoking"], alcohol=p["alcohol"], betel=p["betel"],
                       toluidine_blue=tb, salivary_biomarker=bio, label=p["label"], lesion=kind)
            if lesion_masks:
                les.save(out_dir / "lesions" / name)
                row["lesion_mask"] = f"lesions/{name}"
            rows.append(row)
            idx += 1
    with open(out_dir / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out_dir


def add_markers(root: Path, seed: int = SEED):
    """Back-fill site + clinical-marker columns into an existing synthetic metadata.csv (images untouched;
    same per-patient values that `generate` would draw)."""
    root = Path(root)
    with open(root / "metadata.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if "toluidine_blue" in rows[0]:
        return False
    mrng = np.random.default_rng(seed + 1000)
    cache = {}
    for r in rows:
        if r["patient_id"] not in cache:
            cache[r["patient_id"]] = clinical_markers(mrng, int(r["label"]))
        r["toluidine_blue"], r["salivary_biomarker"] = cache[r["patient_id"]]
        r.setdefault("site", "A")
    keys = ["image", "mask", "patient_id", "site", "age", "sex", "smoking", "alcohol", "betel",
            "toluidine_blue", "salivary_biomarker", "label", "lesion"]
    with open(root / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=900)
    a = ap.parse_args()
    print("wrote", generate(a.patients))
