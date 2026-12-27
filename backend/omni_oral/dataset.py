"""Check a real dataset before training:  python -m omni_oral.dataset <folder>

Reports what the loader understood (column mapping, labels, missing metadata, patients, sites,
masks), unreadable / duplicate images and class balance, so problems surface before a 1-hour run."""
from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .data import EXTRA_FIELDS, META_FIELDS, _missing, load_table, patient_split


def check(root: Path) -> int:
    root = Path(root)
    rows = load_table(root)
    n = len(rows)
    print(f"{root}: {n} images")
    lab = Counter(r["label"] for r in rows)
    print(f"  labels      Benign {lab[0]} | OPMD {lab[1]}  (minority share {min(lab.values()) / n:.1%})")
    pats = Counter(r["patient_id"] for r in rows)
    print(f"  patients    {len(pats)} (images per patient: max {max(pats.values())}, mean {n / len(pats):.2f})")
    mixed = [p for p in pats if len({r['label'] for r in rows if r['patient_id'] == p}) > 1]
    if mixed:
        print(f"  note        {len(mixed)} patients have both labels; the split keeps each patient in one fold")
    sites = Counter(r.get("site", "") or "(none)" for r in rows)
    print(f"  sites       {dict(sites)}" + ("  -> try --holdout-site for external-style validation" if len(sites) > 1 else ""))
    for f in META_FIELDS + EXTRA_FIELDS:
        miss = sum(_missing(r.get(f)) for r in rows)
        print(f"  {f:<19s} missing {miss}/{n}" + ("  (column absent)" if miss == n else ""))
    masks = sum(bool(r.get("mask")) for r in rows)
    print(f"  cavity masks {masks}/{n}" + ("  (U-Net needs masks; without them the ROI falls back to the whole image)" if masks == 0 else ""))
    bad, hashes, sizes = [], {}, []
    for r in rows:
        p = root / r["image"]
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
                h = hashlib.md5(im.convert("RGB").resize((64, 64)).tobytes()).hexdigest()
            hashes.setdefault(h, []).append(r)
        except Exception as e:
            bad.append((r["image"], str(e)[:60]))
    dup = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in dup if len({x["patient_id"] for x in v}) > 1]
    print(f"  unreadable  {len(bad)}" + ("".join(f"\n    {a}: {b}" for a, b in bad[:10])))
    print(f"  duplicates  {sum(len(v) - 1 for v in dup)} near-identical images, {len(cross)} groups span patients (leak risk)")
    if sizes:
        w, h = np.array(sizes).T
        print(f"  resolution  median {int(np.median(w))}x{int(np.median(h))}, min {w.min()}x{h.min()}")
    sp = patient_split(rows)
    print("  split       " + " | ".join(f"{k} {len(v)} (OPMD {sum(r['label'] for r in v)})" for k, v in sp.items()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")))
