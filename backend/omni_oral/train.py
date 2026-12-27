"""End-to-end training of the OMNI-Oral multimodal pipeline (paper Section II-E).

Stages (trained independently, then frozen, exactly like the paper):
  1. Block 1  U-Net oral-cavity segmentation        (BCE loss, Dice monitored)
  2. Block 3a XGBoost DART metadata extractor        (on train-split metadata)
  3. Block 2+3b+4 fusion head on frozen encoder features (weighted BCE)
Plus the paper's ablations: image-only (raw), image-only (segmented), metadata-only,
late fusion (0.8 / 0.2).

    python -m omni_oral.train                # synthetic data (generated on first run)
    python -m omni_oral.train --data data/real
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C
from .data import extract_roi, load_table, meta_from_row, normalize, patient_split, to_tensor
from .degrade import SEVERITIES, degrade
from .quality import gate
from .metrics import binary_report
from .models import FusionHead, UNet, XGBMetaExtractor, build_backbone, dice_coef, weighted_bce
from sklearn.model_selection import StratifiedKFold
from .reliability import meta_dropout, site_balance_p


def ens_loss(rel):
    return rel["imbalance"]["chosen"]

ALL_THREADS = max(1, os.cpu_count() or 1)
HEAD_THREADS = min(4, ALL_THREADS)  # small MLP heads: >4 threads is 5-6x *slower* (sync overhead)
torch.set_num_threads(ALL_THREADS)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_split(root: Path, rows):
    imgs, masks, metas, ys = [], [], [], []
    for r in rows:
        im = Image.open(root / r["image"]).convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
        imgs.append(np.asarray(im, dtype=np.uint8))
        if r.get("mask"):
            mk = Image.open(root / r["mask"]).convert("L").resize((C.IMG_SIZE, C.IMG_SIZE), Image.NEAREST)
            masks.append((np.asarray(mk) > 127).astype(np.uint8))
        else:
            masks.append(np.ones((C.IMG_SIZE, C.IMG_SIZE), np.uint8))
        metas.append(meta_from_row(r))
        ys.append(r["label"])
    return (torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous(),
            torch.from_numpy(np.stack(masks)), np.stack(metas), np.array(ys))


def degraded_copies(imgs_u8, copies, rng, p_enhance=0.5, sev_p=(0.3, 0.4, 0.3)):
    """`copies` low-quality versions of every image (random severity + random op chain).
    Half of them are passed through the upload quality gate, so the classifier also learns
    the distribution of auto-enhanced uploads it will see at inference."""
    out = []
    for c in range(copies):
        batch = []
        for i in range(len(imgs_u8)):
            im = Image.fromarray(imgs_u8[i].permute(1, 2, 0).numpy())
            im = degrade(im, SEVERITIES[rng.choice(3, p=sev_p)], rng)
            if rng.random() < p_enhance:
                im, _ = gate(im)
            batch.append(np.asarray(im.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), np.uint8))
        out.append(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous())
    return out


def augment_split(split, copies, rng):
    """Clean + degraded copies; masks/metadata/labels are repeated (degradations are photometric)."""
    imgs, masks, metas, ys = split
    deg = degraded_copies(imgs, copies, rng)
    return (torch.cat([imgs] + deg), masks.repeat(copies + 1, 1, 1),
            np.concatenate([metas] * (copies + 1)), np.concatenate([ys] * (copies + 1)), deg)


def _seg_batch(imgs_u8, masks_u8, idx, train, deg=None):
    if train and deg:
        # robust training: each sample is drawn clean (35%) or from one of its degraded copies
        pick = np.random.randint(0, len(deg), len(idx))
        pick[np.random.rand(len(idx)) < 0.35] = -1
        x = torch.stack([(imgs_u8 if k < 0 else deg[k])[i] for i, k in zip(idx, pick)]).float() / 255
    else:
        x = imgs_u8[idx].float() / 255
    m = masks_u8[idx].float()[:, None]
    x = F.interpolate(x, (C.SEG_SIZE, C.SEG_SIZE), mode="bilinear", align_corners=False)
    m = F.interpolate(m, (C.SEG_SIZE, C.SEG_SIZE), mode="nearest")
    if train:
        if np.random.rand() < 0.5: x, m = x.flip(3), m.flip(3)
        if np.random.rand() < 0.5: x, m = x.flip(2), m.flip(2)
        k = np.random.randint(4); x, m = torch.rot90(x, k, (2, 3)), torch.rot90(m, k, (2, 3))
        x = x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1))
    return normalize(x.clamp(0, 1)), m


def train_unet(tr, va, te, deg=None):
    log(f"Block 1: training U-Net on {len(tr[0])} images @ {C.SEG_SIZE}px for {C.UNET_EPOCHS} epochs")
    net = UNet()
    opt = torch.optim.Adam(net.parameters(), lr=C.UNET_LR)
    hist, best, best_state = [], -1, None

    def evaluate(split):
        net.eval(); L = D = n = 0
        with torch.no_grad():
            for s in range(0, len(split[0]), 32):
                idx = np.arange(s, min(s + 32, len(split[0])))
                x, m = _seg_batch(split[0], split[1], idx, False)
                lo = net(x)
                L += F.binary_cross_entropy_with_logits(lo, m).item() * len(idx)
                D += dice_coef(lo, m).item() * len(idx); n += len(idx)
        return L / n, D / n

    for ep in range(C.UNET_EPOCHS):
        net.train(); perm = np.random.permutation(len(tr[0])); L = D = n = 0
        for s in range(0, len(perm), C.UNET_BATCH):
            idx = perm[s:s + C.UNET_BATCH]
            x, m = _seg_batch(tr[0], tr[1], idx, True, deg)
            lo = net(x)
            loss = F.binary_cross_entropy_with_logits(lo, m)
            opt.zero_grad(); loss.backward(); opt.step()
            L += loss.item() * len(idx); D += dice_coef(lo.detach(), m).item() * len(idx); n += len(idx)
        vl, vd = evaluate(va)
        hist.append(dict(epoch=ep + 1, train_loss=L / n, train_dice=D / n, val_loss=vl, val_dice=vd))
        log(f"  ep {ep + 1:02d} loss {L / n:.4f} dice {D / n:.4f} | val loss {vl:.4f} dice {vd:.4f}")
        if vd > best:
            best, best_state = vd, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    tl, td = evaluate(te)
    log(f"  U-Net test dice {td:.4f} loss {tl:.4f}")
    return net, dict(history=hist, best_val_dice=best, test_dice=td, test_loss=tl)


@torch.no_grad()
def predict_masks(net, imgs_u8):
    net.eval(); out = []
    for s in range(0, len(imgs_u8), 32):
        x = imgs_u8[s:s + 32].float() / 255
        xs = normalize(F.interpolate(x, (C.SEG_SIZE, C.SEG_SIZE), mode="bilinear", align_corners=False))
        p = torch.sigmoid(net(xs))
        out.append((F.interpolate(p, (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[:, 0] > 0.5).to(torch.uint8))
    return torch.cat(out)


@torch.no_grad()
def encode_fmaps(backbone, imgs_u8, masks):
    """Spatial 960x7x7 encoder maps of the ROI (for the attention head), stored as fp16."""
    out = []
    for s in range(0, len(imgs_u8), 64):
        x = imgs_u8[s:s + 64].float() / 255
        x = torch.stack([extract_roi(x[i], masks[s + i].float()) for i in range(len(x))])
        out.append(backbone.forward_features(normalize(x)).half())
    return torch.cat(out)


@torch.no_grad()
def encode(backbone, imgs_u8, masks=None):
    feats = []
    for s in range(0, len(imgs_u8), 64):
        x = imgs_u8[s:s + 64].float() / 255
        if masks is not None:
            x = torch.stack([extract_roi(x[i], masks[s + i].float()) for i in range(len(x))])
        feats.append(backbone(normalize(x)))
    return torch.cat(feats)


def train_head(name, feats, metas, ys, use_img=True, use_meta=True, seeds=(0, 1, 2, 3, 4)):
    """Several restarts (different seeds); keep the one with the best validation MCC."""
    best = None
    for sd in seeds:
        out = _train_head(name, feats, metas, ys, use_img, use_meta, sd)
        if best is None or out[4] > best[4]:
            best = out
    log(f"  [{name}] test acc {best[1]['accuracy']:.3f} F1 {best[1]['f1']:.3f} MCC {best[1]['mcc']:.3f} AUC {best[1].get('auc', 0):.3f}")
    return best[:4]


def _train_head(name, feats, metas, ys, use_img, use_meta, seed):
    """Train Block 2 projection + Block 3 FC + Block 4 classifier; select epoch on val MCC."""
    torch.manual_seed(C.SEED + seed)
    Xtr, Xva, Xte = feats; Mtr, Mva, Mte = metas; ytr, yva, yte = ys
    head = FusionHead(Xtr.shape[1], use_img=use_img, use_meta=use_meta)
    opt = torch.optim.AdamW(head.parameters(), lr=C.CLS_LR, weight_decay=C.CLS_WD)
    n, k = len(ytr), 2
    w_pos, w_neg = n / (k * max((ytr == 1).sum(), 1)), n / (k * max((ytr == 0).sum(), 1))  # eq. (1)
    yt = torch.tensor(ytr, dtype=torch.float32)
    best, best_state, hist, patience = -2, None, [], 0

    def prob(X, M):
        head.eval()
        with torch.no_grad():
            return torch.sigmoid(head(X, M)).numpy()

    for ep in range(C.CLS_EPOCHS):
        head.train(); perm = torch.randperm(n); L = 0
        for s in range(0, n, C.CLS_BATCH):
            idx = perm[s:s + C.CLS_BATCH]
            loss = weighted_bce(head(Xtr[idx], Mtr[idx]), yt[idx], w_pos, w_neg)
            opt.zero_grad(); loss.backward(); opt.step(); L += loss.item() * len(idx)
        pv = prob(Xva, Mva)
        rv = binary_report(yva, pv)
        hist.append(dict(epoch=ep + 1, train_loss=L / n, val_f1=rv["f1"], val_mcc=rv["mcc"], val_acc=rv["accuracy"]))
        if rv["mcc"] > best + 1e-4:
            best, best_state, patience = rv["mcc"], {kk: v.clone() for kk, v in head.state_dict().items()}, 0
        else:
            patience += 1
            if patience > 40:
                break
    head.load_state_dict(best_state)
    rep = binary_report(yte, prob(Xte, Mte))
    return head, rep, hist, prob(Xte, Mte), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="dataset folder with metadata.csv (default: synthetic)")
    ap.add_argument("--patients", type=int, default=900, help="synthetic patients to generate")
    ap.add_argument("--unet-epochs", type=int, default=C.UNET_EPOCHS)
    ap.add_argument("--reuse", action="store_true", help="reuse trained U-Net + cached encoder features (fast head retraining)")
    ap.add_argument("--aug-copies", type=int, default=3, help="degraded copies per training image (0 = clean-only training)")
    ap.add_argument("--no-robustness-eval", action="store_true", help="skip the degraded test-set evaluation")
    ap.add_argument("--ensemble", type=int, default=7, help="bagged ensemble members")
    ap.add_argument("--no-attention", action="store_true", help="skip the attention-pooling head")
    ap.add_argument("--no-external", action="store_true", help="skip the external (site B) validation")
    ap.add_argument("--no-site-fix", action="store_true", help="disable site x label balancing / metadata dropout")
    ap.add_argument("--out", default=None, help="artifacts folder (default: backend/artifacts); serve it with OMNI_ARTIFACTS")
    ap.add_argument("--holdout-site", default=None, help="put every image of this site in the test split")
    args = ap.parse_args()
    C.UNET_EPOCHS = args.unet_epochs
    if args.out:
        C.ARTIFACTS_DIR = Path(args.out).resolve()
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    t0 = time.time()

    root = Path(args.data) if args.data else C.DATA_DIR / "synthetic"
    if not (root / "metadata.csv").exists():
        if args.data:
            raise SystemExit(f"{root}/metadata.csv not found")
        log(f"Generating synthetic dataset ({args.patients} patients) -> {root}")
        from .synth import generate
        generate(args.patients, root)
    if root.name == "synthetic":
        from .synth import add_markers
        if add_markers(root):
            log("Added simulated clinical-marker columns (toluidine blue, salivary biomarker) to the synthetic table")
    rows = load_table(root)
    sp = patient_split(rows, holdout_site=args.holdout_site)
    log(f"Dataset {root.name}: {len(rows)} images | " + " | ".join(
        f"{k} {len(v)} (OPMD {sum(r['label'] for r in v)})" for k, v in sp.items()))
    data = {k: load_split(root, v) for k, v in sp.items()}
    clean = dict(data)
    if args.aug_copies > 0:
        rng = np.random.default_rng(C.SEED)
        log(f"Degradation augmentation: {args.aug_copies} low-quality copies per train image, 1 per val image")
        data["train"] = augment_split(data["train"], args.aug_copies, rng)
        data["val"] = augment_split(data["val"], 1, rng)
        log(f"  train {len(data['train'][3])} | val {len(data['val'][3])} images after augmentation")
    deg_train = data["train"][4] if len(data["train"]) > 4 else None
    data = {k: v[:4] for k, v in data.items()}

    cache = C.ARTIFACTS_DIR / "feature_cache.pt"
    if args.reuse and cache.exists() and torch.load(cache).get("aug_copies", 0) == args.aug_copies:
        log("Reusing trained U-Net and cached encoder features")
        ck = torch.load(cache)
        from .models import load_segmenter
        unet = load_segmenter(C.ARTIFACTS_DIR)
        seg_metrics, pretrained, feats_seg, feats_raw = ck["seg_metrics"], ck["pretrained"], ck["seg"], ck["raw"]
    else:
        # ---- Block 1
        # U-Net: draws clean or degraded variants on the fly, so an epoch costs the same as before
        if any(r.get("mask") for r in rows):
            unet, seg_metrics = train_unet(clean["train"], data["val"], data["test"], deg_train)
        else:
            from .models import NoSegmentation
            log("Block 1: no cavity masks in this dataset -> segmentation disabled, ROI = whole photo")
            unet, seg_metrics = NoSegmentation(), dict(history=[], best_val_dice=None, test_dice=None, test_loss=None, disabled=True)

        # ---- Block 2 backbone (frozen, ImageNet pretrained) -> features
        backbone, pretrained = build_backbone(True)
        log(f"Block 2: encoding with {C.ENCODER_NAME} (pretrained={pretrained})")
        feats_seg, feats_raw = {}, {}
        for k in ("train", "val", "test"):
            masks = predict_masks(unet, data[k][0])
            feats_seg[k] = encode(backbone, data[k][0], masks)
            feats_raw[k] = encode(backbone, data[k][0])
        C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(dict(seg_metrics=seg_metrics, pretrained=pretrained, seg=feats_seg, raw=feats_raw,
                        aug_copies=args.aug_copies), cache)

    # ---- Block 3 XGBoost
    torch.set_num_threads(HEAD_THREADS)
    # Multi-source data: break the "which dataset is this" shortcut (see reliability.site_balance_p)
    reps = args.aug_copies + 1
    site_tr = np.array([r.get("site", "A") or "A" for r in sp["train"]] * reps)
    site_fix = len(set(site_tr)) > 1 and not args.no_site_fix
    meta_drop = 0.0
    if site_fix:
        has = {s_: np.isfinite(data["train"][2][site_tr == s_, :9]).any(1).mean() for s_ in set(site_tr)}
        if max(has.values()) - min(has.values()) > 0.2:   # metadata present for some sources only
            meta_drop = 0.5
            rng_m = np.random.default_rng(C.SEED)
            data["train"] = (data["train"][0], data["train"][1], meta_dropout(data["train"][2], meta_drop, rng_m), data["train"][3])
            data["val"] = (data["val"][0], data["val"][1], meta_dropout(data["val"][2], meta_drop, rng_m), data["val"][3])
        log(f"Multi-source fix: site x label balanced sampling for the ensemble; metadata coverage by site "
            f"{ {k: round(float(v), 2) for k, v in has.items()} } -> metadata dropout {meta_drop}")
    log("Block 3: fitting XGBoost DART metadata extractor")
    xgb = XGBMetaExtractor().fit(data["train"][2], data["train"][3])
    meta = {k: torch.from_numpy(xgb.transform(data[k][2])) for k in data}
    # Proper stacking: the fusion head sees *out-of-fold* XGBoost outputs on the train split,
    # otherwise it learns to over-trust metadata scores that are optimistic on seen samples.
    oof = np.zeros((len(data["train"][3]), 2), np.float32)
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(data["train"][2], data["train"][3]):
        oof[va_i] = XGBMetaExtractor().fit(data["train"][2][tr_i], data["train"][3][tr_i]).transform(data["train"][2][va_i])
    meta["train"] = torch.from_numpy(oof)
    ys = tuple(data[k][3] for k in ("train", "val", "test"))
    M = tuple(meta[k] for k in ("train", "val", "test"))
    meta_only = binary_report(data["test"][3], meta["test"][:, 1].numpy())
    log(f"  [metadata-only XGB] test F1 {meta_only['f1']:.3f} MCC {meta_only['mcc']:.3f}")

    # ---- Block 4 + ablations
    log("Block 4: training fusion classifier + ablations")
    FS = tuple(feats_seg[k] for k in ("train", "val", "test"))
    FR = tuple(feats_raw[k] for k in ("train", "val", "test"))
    head, early, cls_hist, p_early = train_head("early fusion (proposed)", FS, M, ys)
    _, img_raw, _, _ = train_head("image-only, unsegmented", FR, M, ys, use_meta=False)
    _, img_seg, _, p_img = train_head("image-only, segmented", FS, M, ys, use_meta=False)
    late = binary_report(ys[2], C.LATE_FUSION_W_IMG * p_img + (1 - C.LATE_FUSION_W_IMG) * meta["test"][:, 1].numpy())
    log(f"  [late fusion 0.8/0.2] test F1 {late['f1']:.3f} MCC {late['mcc']:.3f}")

    # ---- Reliability layer (limitations of Sec. III-C): imbalance strategies, bagged ensemble,
    # calibration, operating points, uncertainty, bootstrap CIs
    from .reliability import build, cross_validate, fit_head, predict_logits, sigmoid
    g_tr = [r["patient_id"] for r in sp["train"]] * reps
    g_te = [r["patient_id"] for r in sp["test"]]
    sample_p = site_balance_p(site_tr, ys[0]) if site_fix else None
    ens, reliability = build(FS, M, ys, g_tr, g_te, best_single_p=p_early, K=args.ensemble, sample_p=sample_p)
    reliability["multi_source_fix"] = dict(enabled=site_fix, metadata_dropout=meta_drop)

    # clean (non-augmented) views of every split, for CV / marker ablation / attention head
    n_tr, n_va = len(sp["train"]), len(sp["val"])
    clean_idx = dict(train=slice(0, n_tr), val=slice(0, n_va), test=slice(None))
    meta_raw = {k: data[k][2][clean_idx[k]] for k in ("train", "val", "test")}
    y_clean = {k: data[k][3][clean_idx[k]] for k in ("train", "val", "test")}

    # Patient-grouped 5-fold CV over ALL patients (paper used a single split)
    rows_all = sp["train"] + sp["val"] + sp["test"]
    cv = cross_validate(torch.cat([FS[0][:n_tr], FS[1][:n_va], FS[2]]),
                        np.concatenate([meta_raw["train"], meta_raw["val"], meta_raw["test"]]),
                        np.concatenate([y_clean["train"], y_clean["val"], y_clean["test"]]),
                        [r["patient_id"] for r in rows_all], sites=[r.get("site", "A") or "A" for r in rows_all],
                        site_fix=site_fix, meta_drop=meta_drop)

    # Extra clinical markers (toluidine blue, salivary biomarker): with vs without
    markers = None
    if np.isfinite(data["train"][2][:, 9:]).any():
        log("Clinical-marker ablation: 5 metadata fields vs + toluidine blue / salivary biomarker")
        markers = []
        for cols, name in ((slice(0, 9), "Age, sex, habits (paper)"), (slice(None), "+ toluidine blue & salivary biomarker")):
            xm = XGBMetaExtractor().fit(data["train"][2][:, cols], data["train"][3])
            o = np.zeros((len(data["train"][3]), 2), np.float32)
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(data["train"][2], data["train"][3]):
                o[b_] = XGBMetaExtractor().fit(data["train"][2][a_][:, cols], data["train"][3][a_]).transform(data["train"][2][b_][:, cols])
            mm = (torch.from_numpy(o), torch.from_numpy(xm.transform(data["val"][2][:, cols])), torch.from_numpy(xm.transform(data["test"][2][:, cols])))
            meta_only_r = binary_report(ys[2], mm[2][:, 1].numpy())
            fus = [binary_report(ys[2], sigmoid(predict_logits([fit_head((FS[0], mm[0], ys[0]), (FS[1], mm[1], ys[1]), seed=sd)[0]], FS[2], mm[2])[0]))
                   for sd in range(3)]
            markers.append(dict(name=name, meta_only_mcc=meta_only_r["mcc"], meta_only_auc=meta_only_r.get("auc"),
                                fusion_mcc=round(float(np.mean([f["mcc"] for f in fus])), 4),
                                fusion_auc=round(float(np.mean([f.get("auc", 0) for f in fus])), 4)))
            log(f"  {name:40s} metadata-only MCC {meta_only_r['mcc']:.3f} | fusion MCC {markers[-1]['fusion_mcc']:.3f}")
        avail = np.isfinite(meta_raw["train"][:, 9:]).mean(0)
        markers = dict(results=markers, availability=dict(toluidine_blue=round(float(avail[0]), 3), salivary_biomarker=round(float(avail[1]), 3)),
                       simulated=root.name == "synthetic")

    # Attention-pooling head (paper future work: attention for lesion analysis), clean data only;
    # compared with a global-average-pooling head trained on exactly the same images
    att_head, attention = None, None
    if not args.no_attention:
        from .models import AttentionFusionHead
        log("Attention head: encoding 7x7 ROI feature maps (clean images)")
        bb, _ = build_backbone(True)
        torch.set_num_threads(ALL_THREADS)
        fm = {k: encode_fmaps(bb, clean[k][0], predict_masks(unet, clean[k][0])).float() for k in ("train", "val", "test")}
        torch.set_num_threads(HEAD_THREADS)
        Mc = (M[0][:n_tr], M[1][:n_va], M[2])
        att_scores, gap_scores = [], []
        for sd in range(3):
            h, _, _ = fit_head((fm["train"], Mc[0], y_clean["train"]), (fm["val"], Mc[1], y_clean["val"]), seed=sd,
                               loss=ens_loss(reliability), model_fn=lambda: AttentionFusionHead(fm["train"].shape[1]))
            att_scores.append((binary_report(y_clean["test"], sigmoid(predict_logits([h], fm["test"], Mc[2])[0])), h))
            hg, _, _ = fit_head((FS[0][:n_tr], Mc[0], y_clean["train"]), (FS[1][:n_va], Mc[1], y_clean["val"]), seed=sd, loss=ens_loss(reliability))
            gap_scores.append(binary_report(y_clean["test"], sigmoid(predict_logits([hg], FS[2], Mc[2])[0])))
        att_head = max(att_scores, key=lambda t: t[0]["mcc"])[1]
        summ = lambda L: {m: round(float(np.mean([r.get(m, 0) for r in L])), 4) for m in ("accuracy", "f1", "mcc", "auc")}
        attention = dict(attention=summ([r for r, _ in att_scores]), gap=summ(gap_scores), seeds=3, train_images=n_tr)
        log(f"  attention MCC {attention['attention']['mcc']:.3f} vs global-avg-pool MCC {attention['gap']['mcc']:.3f} (clean train only)")
        del fm

    # ---- save artifacts
    out = C.ARTIFACTS_DIR; out.mkdir(parents=True, exist_ok=True)
    seg_on = not seg_metrics.get("disabled")
    (out / "segmentation.json").write_text(json.dumps({"enabled": seg_on}))
    if seg_on:
        torch.save(unet.state_dict(), out / "unet.pt")
    torch.save({"state": head.state_dict(), "backbone_dim": FS[0].shape[1]}, out / "fusion_head.pt")
    torch.save(ens.state(), out / "ensemble.pt")
    if att_head is not None:
        torch.save({"state": att_head.state_dict(), "fmap_ch": att_head.proj[0].in_channels}, out / "attention_head.pt")
    xgb.model.save_model(str(out / "xgb_meta.json"))

    samples_dir = out / "samples"; shutil.rmtree(samples_dir, ignore_errors=True); samples_dir.mkdir()
    test_rows = sp["test"]; rng = np.random.default_rng(7); samples = []
    for lab in (0, 1):
        cands = [i for i, r in enumerate(test_rows) if r["label"] == lab]
        for i in rng.choice(cands, size=min(5, len(cands)), replace=False):
            r = test_rows[int(i)]; sid = f"s{len(samples):02d}"
            Image.open(root / r["image"]).convert("RGB").save(samples_dir / f"{sid}.png")
            age = r.get("age") or ""
            samples.append(dict(id=sid, age=int(float(age)) if str(age).replace(".", "", 1).isdigit() else None,
                                sex=r.get("sex") or "", smoking=r.get("smoking") or "", alcohol=r.get("alcohol") or "",
                                betel=r.get("betel") or "", label=C.CLASSES[r["label"]], lesion=r.get("lesion", ""),
                                model_prob=float(ens.predict(FS[2][[int(i)]], M[2][[int(i)]])[0][0]),
                                toluidine_blue=r.get("toluidine_blue", ""), salivary_biomarker=r.get("salivary_biomarker", "")))
    (samples_dir / "index.json").write_text(json.dumps(samples, indent=1))

    def strip(r):
        return {k: v for k, v in r.items() if k not in ("roc",)}

    metrics = dict(
        dataset=dict(name=root.name, synthetic=root.name == "synthetic", images=len(rows),
                     patients=len({r["patient_id"] for r in rows}),
                     splits={k: dict(images=len(v), opmd=sum(r["label"] for r in v)) for k, v in sp.items()}),
        encoder=dict(name=C.ENCODER_NAME, pretrained=pretrained, feature_dim=int(FS[0].shape[1])),
        segmentation=seg_metrics,
        classifier=dict(test=early, history=cls_hist),
        ablations=[
            dict(name="Image only · unsegmented", key="img_raw", **strip(img_raw)),
            dict(name="Image only · U-Net ROI", key="img_seg", **strip(img_seg)),
            dict(name="Metadata only · XGBoost", key="meta", **strip(meta_only)),
            dict(name="Late fusion · 0.8 / 0.2", key="late", **strip(late)),
            dict(name="Early fusion · proposed", key="early", **strip(early)),
        ],
        augmentation=dict(degraded_copies_per_train_image=args.aug_copies,
                          ops=["gaussian blur", "motion blur", "sensor noise", "JPEG compression", "low resolution", "bad lighting"],
                          severities=list(SEVERITIES)),
        reliability=reliability, cross_validation=cv, clinical_markers=markers, attention=attention,
        train_seconds=round(time.time() - t0, 1),
        trained_at=time.strftime("%Y-%m-%d %H:%M"),
    )
    if not args.no_external:
        from types import SimpleNamespace
        from .external import evaluate_external
        bb, _ = build_backbone(True)
        torch.set_num_threads(ALL_THREADS)
        P = SimpleNamespace(unet=unet.eval(), backbone=bb, xgb=xgb, ens=ens, single=head.eval(), att=att_head)
        e = reliability["ensemble"]["test"]
        metrics["external"] = evaluate_external(P, internal=dict(accuracy=e["accuracy"], f1=e["f1"], mcc=e["mcc"], auc=e.get("auc"),
                                                                ece=reliability["calibration"]["after"]["ece"]))
    if not args.no_robustness_eval:
        from .robustness import evaluate
        metrics["robustness"] = evaluate(root, sp["test"], clean["test"])
        metrics["train_seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log(f"Done in {metrics['train_seconds']}s. Artifacts -> {out}")


if __name__ == "__main__":
    main()
