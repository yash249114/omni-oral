"""Convert public oral-photo datasets into the pipeline's metadata.csv schema.

    python -m omni_oral.importers oraltrid   # data/raw/OralTriD  -> data/real_oraltrid
    python -m omni_oral.importers code       # data/raw/CODE*     -> data/real_code
    python -m omni_oral.importers bmiocd     # data/raw/BMIOCD*   -> data/real_bmiocd
    python -m omni_oral.importers merge      # all of the above   -> data/real (site column = source)

Images are downscaled (longest side 640 px) to keep training on CPU practical. Label mapping:
OPMD / oral cancer -> 1, benign / normal / variation of normal -> 0 (the paper merges OPMD + OCA).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .config import DATA_DIR

RAW = DATA_DIR / "raw"
MAX_SIDE = 640
FIELDS = ["image", "mask", "lesion_mask", "patient_id", "site", "age", "sex", "smoking", "alcohol", "betel",
          "toluidine_blue", "salivary_biomarker", "label", "lesion"]


def _save_img(src: Path, dst: Path):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    size0 = im.size
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=92)
    return size0, im.size


def _poly_mask(shapes, size0, size, dst: Path):
    m = Image.new("L", size0, 0)
    d = ImageDraw.Draw(m)
    for pts in shapes:
        if len(pts) >= 3:
            d.polygon([tuple(map(float, p)) for p in pts], fill=255)
    m = m.resize(size, Image.NEAREST)
    dst.parent.mkdir(parents=True, exist_ok=True)
    m.save(dst)


def _group_duplicates(out: Path, rows):
    """Near-identical photos (same 64x64 thumbnail hash) are almost always the same patient shot
    twice: give them one patient id so they can never land in both train and test."""
    import hashlib
    first = {}
    n = 0
    for r in rows:
        with Image.open(out / r["image"]) as im:
            h = hashlib.md5(im.convert("RGB").resize((64, 64)).tobytes()).hexdigest()
        if h in first and first[h] != r["patient_id"]:
            r["patient_id"] = first[h]; n += 1
        first.setdefault(h, r["patient_id"])
    if n:
        print(f"  grouped {n} near-duplicate images under their first patient id")


def _write(out: Path, rows):
    out.mkdir(parents=True, exist_ok=True)
    if rows and not rows[0]["image"].startswith(".."):
        _group_duplicates(out, rows)
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in FIELDS} for r in rows])
    lab = [int(r["label"]) for r in rows]
    print(f"{out}: {len(rows)} images | OPMD/OCA {sum(lab)} | benign/normal {len(lab) - sum(lab)}")


def oraltrid(src=RAW / "OralTriD", out=DATA_DIR / "real_oraltrid"):
    """OralTriD (Zenodo 15702341, CC BY 4.0): leukoplakia (OLK) + lichen planus (OLP) = OPMD,
    benign ulcer (OBU) = benign. LabelMe lesion polygons. No patient ids, no metadata."""
    rows = []
    for cls, lab in (("OLK", 1), ("OLP", 1), ("OBU", 0)):
        for img in sorted((src / cls / "Images").iterdir()):
            stem = img.stem
            name = f"{stem}.jpg"
            size0, size = _save_img(img, out / "images" / name)
            ann = src / cls / "Annotations" / f"{stem}.json"
            les = ""
            if ann.exists():
                d = json.loads(ann.read_text(encoding="utf-8"))
                size0 = (d.get("imageWidth", size0[0]), d.get("imageHeight", size0[1]))
                _poly_mask([s["points"] for s in d["shapes"]], size0, size, out / "lesions" / f"{stem}.png")
                les = f"lesions/{stem}.png"
            rows.append(dict(image=f"images/{name}", lesion_mask=les, patient_id=f"OT-{stem}", site="OralTriD",
                             label=lab, lesion={"OLK": "leukoplakia", "OLP": "lichen planus", "OBU": "benign ulcer"}[cls]))
    _write(out, rows)


def _code_meta(xlsx: Path):
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, read_only=True).worksheets[0]
    used = lambda v: "Yes" if str(v).strip().lower() in {"current user", "former user", "current", "former"} else "No"
    out = {}
    for r in list(ws.iter_rows(values_only=True))[2:]:
        if not r or not r[1]:
            continue
        out[str(r[1]).strip()] = dict(
            age=r[2] if isinstance(r[2], (int, float)) else "", sex=str(r[3] or "").strip(),
            smoking=used(r[16]), alcohol=used(r[37]),
            # betel quid = areca nut and/or smokeless (chewed) tobacco
            betel="Yes" if "Yes" in (used(r[29]), used(r[21])) else "No")
    return out


def code(src=RAW / "CODE", out=DATA_DIR / "real_code", normals_per_patient=1, seed=0):
    """CODE (Figshare 30550889 v5, licence not stated -> local research use only). Folders:
    01 normal, 02 variations from normal (benign, 0), 03 OPMD, 04 oral cancer (1). Patient
    metadata (age, sex, smoking, alcohol, areca/smokeless tobacco) from the bundled xlsx.
    Normal mucosa is ~97 % of the images; keep `normals_per_patient` per person so one site of
    healthy mouths does not swamp the positives."""
    root = next(src.iterdir())
    meta = _code_meta(next(root.glob("*.xlsx")))
    rng = np.random.default_rng(seed)
    classes = [("01.", 0, "normal"), ("02.", 0, "variation of normal"), ("03.", 1, "OPMD"), ("04.", 1, "oral cancer")]
    rows = []
    for d in sorted(root.iterdir()):
        cls = next((c for c in classes if d.name.startswith(c[0])), None)
        if cls is None or not d.is_dir():
            continue
        for pdir in sorted(d.iterdir()):
            imgs = sorted(f for f in pdir.rglob("*") if f.parent.name.lower() == "unannotated" and not f.name.startswith("._") and f.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if cls[0] == "01." and len(imgs) > normals_per_patient:
                imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), normals_per_patient, replace=False))]
            m = meta.get(pdir.name, {})
            for f in imgs:
                name = f"{cls[0][:2]}_{f.stem}.jpg"
                _save_img(f, out / "images" / name)
                rows.append(dict(image=f"images/{name}", patient_id=f"CODE-{pdir.name}", site="CODE", label=cls[1], lesion=cls[2], **m))
    _write(out, rows)


def merge(names=("real_oraltrid", "real_code", "real_bmiocd"), out=DATA_DIR / "real"):
    """Concatenate converted datasets; paths are rewritten relative to data/real."""
    rows = []
    for n in names:
        p = DATA_DIR / n / "metadata.csv"
        if not p.exists():
            print(f"skip {n} (not converted)")
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("image", "mask", "lesion_mask"):
                    if r.get(k):
                        r[k] = f"../{n}/{r[k]}"
                rows.append(r)
    _write(out, rows)


if __name__ == "__main__":
    {"oraltrid": oraltrid, "code": code, "merge": merge}[sys.argv[1]]()
