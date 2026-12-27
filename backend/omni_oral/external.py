"""External-style validation + weakly-supervised lesion localisation.

Paper limitation (Sec. III-C): data "derived from a single population", so results may not
generalise. Without access to a second real cohort, the closest honest check is to score the frozen,
fully-trained pipeline on data from a source it has never seen. `synth.DOMAINS["B"]` is a different
simulated clinic (camera, optics, skin-tone mix, lesion size, age and betel-quid prevalence). Nothing
from site B is used for training, calibration or threshold selection.

Site B images also carry lesion masks, so the explanation maps can be scored with the pointing game
(is the hottest pixel on the lesion?), a standard check for weakly-supervised localisation.

    python -m omni_oral.external            # re-run on the current artifacts
    python -m omni_oral.external --data D   # any labelled folder (real external cohort)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C
from .data import extract_roi, load_table, meta_from_row, normalize, roi_box
from .metrics import binary_report
from .quality import gate
from .reliability import bootstrap_ci, calib_stats, sens_spec, sigmoid

EXT_DIR = C.DATA_DIR / "external_siteB"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def ensure_site_b(n_patients=260):
    if not (EXT_DIR / "metadata.csv").exists():
        from .synth import generate
        log(f"Generating external site-B cohort ({n_patients} patients, unseen camera + population) -> {EXT_DIR}")
        generate(n_patients, EXT_DIR, seed=C.SEED + 7, domain="B", lesion_masks=True, prefix="B")
    return EXT_DIR


def _crop_like_roi(m: torch.Tensor, box):
    if box is None:
        return F.interpolate(m[None, None], (C.IMG_SIZE, C.IMG_SIZE), mode="nearest")[0, 0]
    y0, y1, x0, x1 = box
    return F.interpolate(m[None, None, y0:y1, x0:x1], (C.IMG_SIZE, C.IMG_SIZE), mode="nearest")[0, 0]


def run_batch(P, pil_images, metas, lesion_masks=None, bs=32):
    """Score images through the served pipeline (quality gate -> U-Net -> ROI -> encoder ->
    XGB -> calibrated ensemble), plus Grad-CAM / attention maps for localisation."""
    from .train import predict_masks
    probs, uncs, raw_single, p_att, hits = [], [], [], [], dict(gradcam=[], attention=[], random=[], centre=[])
    for s in range(0, len(pil_images), bs):
        ims = [gate(im)[0] for im in pil_images[s:s + bs]]
        u8 = torch.from_numpy(np.stack([np.asarray(im.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), np.uint8)
                                        for im in ims])).permute(0, 3, 1, 2).contiguous()
        masks = predict_masks(P.unet, u8)
        x = u8.float() / 255
        boxes = [roi_box(masks[i].float()) for i in range(len(x))]
        roi = torch.stack([extract_roi(x[i], masks[i].float()) for i in range(len(x))])
        with torch.no_grad():
            fmap = P.backbone.forward_features(normalize(roi))
        mv = np.stack(metas[s:s + bs])
        mfeat = torch.from_numpy(P.xgb.transform(mv))
        fm = fmap.detach().requires_grad_(True)
        feat = P.backbone.forward_head(fm)
        logits = torch.stack([h(feat, mfeat) for h in P.ens.heads])          # (K, B)
        logits.mean(0).sum().backward()
        cam = F.relu((fm.grad.mean((2, 3), keepdim=True) * fm).sum(1))       # (B,7,7)
        L = logits.detach().numpy()
        probs.append(sigmoid(L.mean(0) / P.ens.T)); uncs.append(sigmoid(L).std(0))
        if P.single is not None:
            with torch.no_grad():
                raw_single.append(sigmoid(P.single(feat.detach(), mfeat).numpy()))
        att = None
        if P.att is not None:
            with torch.no_grad():
                lo, att = P.att(fmap, mfeat, return_att=True)
            p_att.append(sigmoid(lo.numpy()))
        if lesion_masks is not None:
            for i in range(len(x)):
                les = lesion_masks[s + i]
                if les is None or les.sum() < 4:
                    continue
                lr = _crop_like_roi(torch.from_numpy(les).float(), boxes[i])
                lr = F.max_pool2d(lr[None, None], 15, 1, 7)[0, 0] > 0.5      # ~7 px tolerance
                if lr.sum() == 0:
                    continue
                up = F.interpolate(cam[i][None, None].detach(), (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
                yx = divmod(int(up.argmax()), C.IMG_SIZE)
                hits["gradcam"].append(bool(lr[yx]))
                if att is not None:
                    ua = F.interpolate(att[i][None], (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
                    hits["attention"].append(bool(lr[divmod(int(ua.argmax()), C.IMG_SIZE)]))
                hits["random"].append(float(lr.float().mean()))
                hits["centre"].append(bool(lr[C.IMG_SIZE // 2, C.IMG_SIZE // 2]))
    cat = lambda v: np.concatenate(v) if v else None
    return cat(probs), cat(uncs), cat(raw_single), cat(p_att), hits


def evaluate_external(P, root=None, internal=None):
    root = root or ensure_site_b()
    rows = load_table(root)
    log(f"External validation on {root.name}: {len(rows)} images, {len({r['patient_id'] for r in rows})} patients "
        f"(OPMD {sum(r['label'] for r in rows)})")
    ims = [Image.open(root / r["image"]).convert("RGB") for r in rows]
    metas = [meta_from_row(r) for r in rows]
    les = [(np.asarray(Image.open(root / r["lesion_mask"]).convert("L").resize((C.IMG_SIZE, C.IMG_SIZE), Image.NEAREST)) > 127)
           if r.get("lesion_mask") else None for r in rows]
    y = np.array([r["label"] for r in rows]); g = [r["patient_id"] for r in rows]
    p, u, ps, pa, hits = run_batch(P, ims, metas, les)
    rep = binary_report(y, p)
    out = dict(name=root.name, images=len(rows), patients=len(set(g)), opmd=int(y.sum()),
               ensemble=dict(test={k: v for k, v in rep.items() if k != "roc"}, ci95=bootstrap_ci(y, p, g),
                             calibration={k: v for k, v in calib_stats(y, p).items()},
                             operating_points=[dict(name="Default 0.5", **sens_spec(y, p, 0.5)),
                                               dict(name="Screening threshold (from internal val)", **sens_spec(y, p, P.ens.thresholds["screen"]))],
                             indeterminate_rate=round(float(((u > P.ens.unc_cut) | (np.abs(p - 0.5) < 0.1)).mean()), 4),
                             mean_uncertainty=round(float(u.mean()), 4)))
    if ps is not None:
        rs = binary_report(y, ps)
        out["single"] = dict(test={k: v for k, v in rs.items() if k != "roc"}, ece=calib_stats(y, ps)["ece"])
    if pa is not None:
        ra = binary_report(y, pa)
        out["attention"] = dict(test={k: v for k, v in ra.items() if k != "roc"})
    if hits["gradcam"]:
        out["localisation"] = dict(
            lesions=len(hits["gradcam"]),
            pointing_gradcam=round(float(np.mean(hits["gradcam"])), 4),
            pointing_attention=round(float(np.mean(hits["attention"])), 4) if hits["attention"] else None,
            random_baseline=round(float(np.mean(hits["random"])), 4),
            centre_baseline=round(float(np.mean(hits["centre"])), 4))
    if internal is not None:
        out["internal_reference"] = internal
    e = out["ensemble"]["test"]
    log(f"  site B ensemble: acc {e['accuracy']:.3f} F1 {e['f1']:.3f} MCC {e['mcc']:.3f} AUC {e.get('auc', 0):.3f} "
        f"| ECE {out['ensemble']['calibration']['ece']:.3f}")
    if "localisation" in out:
        lo = out["localisation"]
        log(f"  pointing game ({lo['lesions']} lesions): Grad-CAM {lo['pointing_gradcam']:.2f} | attention {lo['pointing_attention']} "
            f"| random {lo['random_baseline']:.2f} | centre {lo['centre_baseline']:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="external labelled dataset (default: simulated site B)")
    a = ap.parse_args()
    from pathlib import Path
    from .inference import Pipeline
    P = Pipeline()
    mp = C.ARTIFACTS_DIR / "metrics.json"
    m = json.loads(mp.read_text())
    rel = m.get("reliability", {})
    internal = None
    if rel:
        e = rel["ensemble"]["test"]
        internal = dict(accuracy=e["accuracy"], f1=e["f1"], mcc=e["mcc"], auc=e.get("auc"), ece=rel["calibration"]["after"]["ece"])
    res = evaluate_external(P, Path(a.data) if a.data else None, internal=internal)
    m["external"] = res
    mp.write_text(json.dumps(m, indent=1, default=float))
    log("metrics.json updated")


if __name__ == "__main__":
    main()
