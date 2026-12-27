"""Data loading, metadata encoding (Table 2 of the paper) and ROI extraction."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import IMG_SIZE, MEAN, STD, SEED

META_FIELDS = ["age", "sex", "smoking", "alcohol", "betel"]
# Paper, Sec. III-C: "incorporating additional investigation findings such as salivary biomarkers and
# Toluidine blue test results ... is also believed to enhance the model's accuracy". Both are optional
# columns; a missing value is encoded as NaN, which XGBoost routes through its learned default branch.
EXTRA_FIELDS = ["toluidine_blue", "salivary_biomarker"]
META_NAMES = ["Age", "Sex: Female", "Sex: Male", "Smoking: No", "Smoking: Yes",
              "Alcohol: No", "Alcohol: Yes", "Betel quid: No", "Betel quid: Yes",
              "Toluidine blue", "Salivary biomarker"]
AGE_MIN, AGE_MAX = 18.0, 90.0
_MISSING = {"", "na", "n/a", "nan", "none", "null", "unknown", "?", "not done", "-"}


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in _MISSING


def _yes(v) -> float:
    if _missing(v):
        return np.nan
    return float(str(v).strip().lower() in {"yes", "y", "1", "true", "positive", "pos", "+", "current", "former"})


def _num(v) -> float:
    try:
        return np.nan if _missing(v) else float(v)
    except ValueError:
        return np.nan


def encode_meta(age, sex, smoking, alcohol, betel, toluidine_blue=None, salivary_biomarker=None) -> np.ndarray:
    """11-d vector: min-max age + one-hot(sex, smoking, alcohol, betel) + 2 optional clinical markers.
    Unknown values become NaN in *both* one-hot slots (XGBoost handles missing natively)."""
    a = _num(age)
    a = np.clip((a - AGE_MIN) / (AGE_MAX - AGE_MIN), 0, 1) if not np.isnan(a) else np.nan
    sx = str(sex).strip().lower()
    male = np.nan if _missing(sex) else float(sx in {"male", "m", "1"})
    s, al, b = _yes(smoking), _yes(alcohol), _yes(betel)
    return np.array([a, 1 - male, male, 1 - s, s, 1 - al, al, 1 - b, b,
                     _yes(toluidine_blue), _num(salivary_biomarker)], dtype=np.float32)


def meta_from_row(r: dict) -> np.ndarray:
    return encode_meta(r.get("age"), r.get("sex"), r.get("smoking"), r.get("alcohol"), r.get("betel"),
                       r.get("toluidine_blue"), r.get("salivary_biomarker"))


# --------------------------------------------------------------- real-dataset loading
# Column names seen in public / clinical oral-lesion datasets, mapped onto the pipeline's schema.
ALIASES = {
    "image": ["image", "img", "file", "filename", "file_name", "path", "image_path", "photo"],
    "mask": ["mask", "mask_path", "segmentation", "cavity_mask"],
    "patient_id": ["patient_id", "patient", "pid", "subject", "subject_id", "case_id", "patientid"],
    "site": ["site", "centre", "center", "hospital", "source", "device", "camera", "population"],
    "age": ["age", "age_years"],
    "sex": ["sex", "gender"],
    "smoking": ["smoking", "smoker", "tobacco", "tobacco_smoking", "cigarette"],
    "alcohol": ["alcohol", "alcohol_use", "drinking"],
    "betel": ["betel", "betel_quid", "betel_quid_chewing", "areca", "areca_nut", "chewing", "pan"],
    "toluidine_blue": ["toluidine_blue", "tb", "tb_test", "toluidine"],
    "salivary_biomarker": ["salivary_biomarker", "biomarker", "saliva", "il8", "il_8", "salivary_il8"],
    "label": ["label", "class", "diagnosis", "target", "category", "y"],
}
POSITIVE_LABELS = {"1", "opmd", "oca", "malignant", "cancer", "suspicious", "positive", "leukoplakia",
                   "erythroplakia", "osmf", "oral submucous fibrosis", "lichen planus", "high risk", "pre-cancer",
                   "precancer", "premalignant", "potentially malignant"}
NEGATIVE_LABELS = {"0", "benign", "normal", "healthy", "negative", "non-suspicious", "low risk", "ulcer",
                   "fibroma", "variation of normal"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_label(v) -> int:
    t = str(v).strip().lower()
    if t in POSITIVE_LABELS:
        return 1
    if t in NEGATIVE_LABELS:
        return 0
    raise ValueError(f"unrecognised label {v!r}: use 0/1 or Benign/OPMD")


def _canon(header: list[str]) -> dict[str, str]:
    norm = {h: h.strip().lower().replace(" ", "_").replace("-", "_") for h in header}
    out = {}
    for key, names in ALIASES.items():
        for h, n in norm.items():
            if n in names and key not in out:
                out[key] = h
    return out


def _folder_table(root: Path):
    """No metadata.csv: accept <root>/<class>/<image> (class folder = Benign/OPMD/normal/oca/...)."""
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            lab = parse_label(d.name)
        except ValueError:
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append(dict(image=str(f.relative_to(root)), label=lab, patient_id=f.stem))
    if not rows:
        raise SystemExit(f"{root}: no metadata.csv and no class sub-folders (e.g. benign/, opmd/) with images")
    return rows


def load_table(root: Path):
    """Read a dataset table. Accepts the native schema, common column aliases, label strings,
    missing metadata, and (with no CSV) a class-per-folder layout. Missing patient ids fall back to
    the image name, i.e. one image per patient (a pessimistic, leak-free assumption)."""
    root = Path(root)
    csv_path = next((root / n for n in ("metadata.csv", "labels.csv", "data.csv") if (root / n).exists()), None)
    if csv_path is None:
        return _folder_table(root)
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    if not raw:
        raise SystemExit(f"{csv_path} is empty")
    cols = _canon(list(raw[0].keys()))
    if "image" not in cols or "label" not in cols:
        raise SystemExit(f"{csv_path}: need at least an image column and a label column (found {list(raw[0])})")
    rows = []
    for r in raw:
        out = {k: r[h] for k, h in cols.items()}
        out["label"] = parse_label(out["label"])
        out.setdefault("patient_id", Path(out["image"]).stem)
        if _missing(out.get("patient_id")):
            out["patient_id"] = Path(out["image"]).stem
        if _missing(out.get("mask")):
            out.pop("mask", None)
        out["lesion"] = r.get("lesion", "")
        if r.get("lesion_mask"):
            out["lesion_mask"] = r["lesion_mask"]
        rows.append(out)
    return rows


def patient_split(rows, ratios=(0.6, 0.2, 0.2), seed=SEED, holdout_site=None):
    """60/20/20 split keeping all images of a patient in one split, stratified by (patient) label.
    A patient with any OPMD image counts as OPMD for stratification, so mixed-label patients never
    straddle two splits. `holdout_site`: every image from that site goes to test (external-style
    validation on an unseen source); the remaining patients are split train/val 75/25."""
    rng = np.random.default_rng(seed)
    pat_rows, pat_label = {}, {}
    for r in rows:
        pid = r["patient_id"]
        pat_rows.setdefault(pid, []).append(r)
        pat_label[pid] = max(pat_label.get(pid, 0), int(r["label"]))
    split = {"train": [], "val": [], "test": []}
    if holdout_site is not None:
        ext = {pid for pid, rs in pat_rows.items() if any(str(x.get("site", "")) == str(holdout_site) for x in rs)}
        if not ext:
            raise SystemExit(f"no rows with site == {holdout_site!r}")
        for pid in ext:
            split["test"].extend(pat_rows.pop(pid))
        ratios = (0.75, 0.25, 0.0)
    by_label = {}
    for pid in pat_rows:
        by_label.setdefault(pat_label[pid], []).append(pid)
    for _, ids in sorted(by_label.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        a, b = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
        if holdout_site is not None:
            b = n
        for name, chunk in (("train", ids[:a]), ("val", ids[a:b]), ("test", ids[b:])):
            for pid in chunk:
                split[name].extend(pat_rows[pid])
    return split


def to_tensor(img: Image.Image, size: int = IMG_SIZE) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return t


def normalize(t: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(MEAN).view(-1, 1, 1) if t.dim() == 3 else torch.tensor(MEAN).view(1, -1, 1, 1)
    s = torch.tensor(STD).view(-1, 1, 1) if t.dim() == 3 else torch.tensor(STD).view(1, -1, 1, 1)
    return (t - m) / s


def roi_box(mask: torch.Tensor, margin: float = 0.12):
    """(y0, y1, x0, x1) of the cavity crop, or None when segmentation failed."""
    H, W = mask.shape
    ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
    if len(ys) < 0.01 * H * W:
        return None
    y0, y1, x0, x1 = ys.min().item(), ys.max().item(), xs.min().item(), xs.max().item()
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    return max(0, y0 - my), min(H, y1 + my + 1), max(0, x0 - mx), min(W, x1 + mx + 1)


def extract_roi(img: torch.Tensor, mask: torch.Tensor, margin: float = 0.12, size: int = IMG_SIZE):
    """Crop the oral cavity (with a margin, so the ROI may exceed the cavity) and blank the
    background. img: (3,H,W) in [0,1]; mask: (H,W) in {0,1}. Returns (3,size,size)."""
    box = roi_box(mask, margin)
    if box is None:  # segmentation failed -> fall back to whole image
        return F.interpolate(img[None], (size, size), mode="bilinear", align_corners=False)[0]
    y0, y1, x0, x1 = box
    # soften mask edges (dilate) so the lip boundary / peri-lesional tissue is retained
    soft = F.max_pool2d(mask[None, None].float(), 9, 1, 4)[0, 0]
    masked = img * (0.15 + 0.85 * soft)[None]
    crop = masked[:, y0:y1, x0:x1]
    return F.interpolate(crop[None], (size, size), mode="bilinear", align_corners=False)[0]


# --------------------------------------------------------------- leakage control
def dhash(path, size: int = 16) -> np.ndarray:
    """256-bit difference hash: robust to re-encoding / resizing, so it finds the same photo saved twice."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def dedup_groups(rows, root, max_bits: int = 10):
    """Merge patients whose photos are near-duplicates (Hamming distance <= max_bits of 256) into one
    group, so the same picture can never sit in train and test at once. Returns (rows with
    patient_id replaced by the group id and the original kept in orig_patient_id, audit dict)."""
    root = Path(root)
    H = np.stack([dhash(root / r["image"]) for r in rows])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    n = len(rows)
    for i in range(n):
        for j in np.nonzero(D[i, i + 1:] <= max_bits)[0] + i + 1:
            if rows[i]["patient_id"] != rows[j]["patient_id"]:
                pairs.append((i, int(j), int(D[i, j])))
            parent[find(rows[i]["patient_id"])] = find(rows[int(j)]["patient_id"])
    old = patient_split(rows)
    where = {r["image"]: k for k, v in old.items() for r in v}
    cross = [(i, j, d) for i, j, d in pairs if where[rows[i]["image"]] != where[rows[j]["image"]]]
    conflict = [(i, j, d) for i, j, d in pairs if int(rows[i]["label"]) != int(rows[j]["label"])]
    out = []
    for r in rows:
        r = dict(r)
        r["orig_patient_id"] = r["patient_id"]
        r["patient_id"] = "G-" + str(find(r["patient_id"]))
        out.append(r)
    audit = dict(threshold_bits=max_bits, duplicate_pairs=len(pairs), cross_split_pairs_in_naive_split=len(cross),
                 label_conflicts=len(conflict), patients_before=len({r["patient_id"] for r in rows}),
                 groups_after=len({r["patient_id"] for r in out}),
                 examples=[(rows[i]["image"], rows[j]["image"], d) for i, j, d in sorted(cross, key=lambda t: t[2])[:8]])
    return out, audit


def leak_free_split(rows, root, split_file=None):
    """Patient split after near-duplicate grouping. If `split_file` ({image: {split, group}} written at
    training time) exists, it is used verbatim so evaluation reproduces the training split exactly."""
    import json
    if split_file is not None and Path(split_file).exists():
        m = json.loads(Path(split_file).read_text())
        sp = {"train": [], "val": [], "test": []}
        for r in rows:
            if r["image"] in m:
                r = dict(r, orig_patient_id=r["patient_id"], patient_id=m[r["image"]]["group"])
                sp[m[r["image"]]["split"]].append(r)
        return sp, None
    grouped, audit = dedup_groups(rows, root)
    return patient_split(grouped), audit
