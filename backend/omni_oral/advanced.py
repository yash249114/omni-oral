"""OMNI-Oral v3: multi-backbone, test-time-augmented, conformal ensemble (real-data training).

What it adds on top of the paper pipeline (train.py), all trained on frozen encoder features:

  * leakage audit: near-duplicate photos (perceptual hash) are merged into one patient group before
    the split, so the same picture can never be in train and test
  * three ImageNet / self-supervised encoders compared head to head: MobileNetV3-Large (the paper's),
    ConvNeXt-Tiny (ImageNet-22k) and DINOv2 ViT-S/14 (self-supervised LVD-142M)
  * horizontal-flip test-time augmentation (and flips + degraded copies as training augmentation)
  * a bagged deep ensemble per encoder; the encoder combination is chosen on VALIDATION only
  * temperature scaling, screening / Youden thresholds, uncertainty band (as before) plus Mondrian
    split-conformal prediction sets with a per-class 90 % coverage guarantee
  * patient-grouped 5-fold CV + leave-one-site-out of the chosen configuration, per-site breakdown
  * robustness of the final model on a degraded copy of the test split

    python -m omni_oral.advanced --data data/real --out artifacts_real
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .data import leak_free_split, load_table, normalize
from .metrics import binary_report
from .models import AttentionFusionHead, FusionHead, XGBMetaExtractor
from .reliability import (_err_auc, bootstrap_ci, calib_stats, choose_thresholds, fit_head, fit_temperature,
                          meta_dropout, predict_logits, selective, sens_spec, sigmoid, site_balance_p)
from .train import degraded_copies, load_split

ALL_THREADS = max(1, os.cpu_count() or 1)
HEAD_THREADS = min(4, ALL_THREADS)

BACKBONES = [
    dict(key="mnv3", timm="mobilenetv3_large_100", name="MobileNetV3-L · paper", kw={}),
    dict(key="convnext", timm="convnext_tiny.fb_in22k_ft_in1k", name="ConvNeXt-T · IN-22k", kw={}),
    dict(key="dinov2", timm="vit_small_patch14_dinov2.lvd142m", name="DINOv2 ViT-S/14 · self-sup.", kw=dict(img_size=224)),
]
ALPHA = 0.10  # conformal miscoverage: sets contain the true class >= 90 % of the time, per class


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_backbone(spec):
    import timm
    m = timm.create_model(spec["timm"], pretrained=True, num_classes=0, **spec["kw"]).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def encode(m, imgs_u8, flip=False, bs=48):
    out = []
    for s in range(0, len(imgs_u8), bs):
        x = imgs_u8[s:s + bs].float() / 255
        if flip:
            x = x.flip(3)
        out.append(m(normalize(x)))
    return torch.cat(out)


# ------------------------------------------------------------------ conformal prediction
def conformal_fit(y, p, alpha=ALPHA):
    """Mondrian (class-conditional) split conformal: one score quantile per class, so the coverage
    guarantee holds for OPMD cases on their own (not only on average over an imbalanced mix)."""
    y, p = np.asarray(y), np.asarray(p)
    q = {}
    for c in (0, 1):
        s = 1 - (p[y == c] if c == 1 else 1 - p[y == c])     # nonconformity = 1 - P(true class)
        n = len(s)
        lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        q[c] = float(np.quantile(s, lvl, method="higher"))
    return q


def conformal_sets(p, q):
    p = np.asarray(p)
    has0 = (1 - (1 - p)) <= q[0]   # score for class 0 = p
    has1 = (1 - p) <= q[1]
    return has0, has1


def conformal_report(y, p, q):
    y = np.asarray(y)
    h0, h1 = conformal_sets(p, q)
    cover = np.where(y == 1, h1, h0)
    size = h0.astype(int) + h1.astype(int)
    single = size == 1
    acc_single = float(((h1[single]).astype(int) == y[single]).mean()) if single.any() else None
    return dict(alpha=ALPHA, target_coverage=1 - ALPHA, q=q,
                coverage=round(float(cover.mean()), 4),
                coverage_opmd=round(float(cover[y == 1].mean()), 4) if (y == 1).any() else None,
                coverage_benign=round(float(cover[y == 0].mean()), 4) if (y == 0).any() else None,
                singleton_rate=round(float(single.mean()), 4), both_rate=round(float((size == 2).mean()), 4),
                empty_rate=round(float((size == 0).mean()), 4),
                singleton_accuracy=round(acc_single, 4) if acc_single is not None else None)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="artifacts_real")
    ap.add_argument("--members", type=int, default=5, help="bagged heads per encoder")
    ap.add_argument("--reuse", action="store_true", help="reuse cached encoder features")
    ap.add_argument("--no-site-fix", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    torch.set_num_threads(ALL_THREADS)
    root, out = Path(a.data), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "feature_cache_v3.pt"

    # ---- leak-free split
    rows = load_table(root)
    sp, audit = leak_free_split(rows, root)
    pats = [{r["patient_id"] for r in sp[k]} for k in ("train", "val", "test")]
    assert not (pats[0] & pats[1] or pats[0] & pats[2] or pats[1] & pats[2]), "patient/duplicate group leaks across splits"
    log(f"Leakage audit: {audit['duplicate_pairs']} near-duplicate photo pairs across different 'patients' "
        f"({audit['cross_split_pairs_in_naive_split']} straddled train/val/test in the previous split) -> "
        f"{audit['patients_before']} ids merged into {audit['groups_after']} groups")
    (out / "split.json").write_text(json.dumps({r["image"]: dict(split=k, group=r["patient_id"]) for k, v in sp.items() for r in v}))
    log("Split: " + " | ".join(f"{k} {len(v)} (OPMD {sum(r['label'] for r in v)})" for k, v in sp.items()))
    data = {k: load_split(root, v) for k, v in sp.items()}
    n_tr, n_va, n_te = (len(sp[k]) for k in ("train", "val", "test"))

    # ---- features: every encoder, clean + flipped, plus one degraded copy of train (and of test, for robustness)
    if a.reuse and cache.exists():
        log("Reusing cached encoder features"); FEAT = torch.load(cache)
    else:
        rng = np.random.default_rng(C.SEED)
        deg_tr = degraded_copies(data["train"][0], 1, rng)[0]
        deg_te = degraded_copies(data["test"][0], 1, np.random.default_rng(C.SEED + 1), sev_p=(0.0, 1.0, 0.0))[0]
        FEAT = {}
        for spec in BACKBONES:
            t1 = time.time(); m = load_backbone(spec); f = {}
            for k in ("train", "val", "test"):
                f[k] = encode(m, data[k][0]); f[k + "_flip"] = encode(m, data[k][0], flip=True)
            f["train_deg"], f["train_deg_flip"] = encode(m, deg_tr), encode(m, deg_tr, flip=True)
            f["test_deg"], f["test_deg_flip"] = encode(m, deg_te), encode(m, deg_te, flip=True)
            FEAT[spec["key"]] = f
            log(f"Encoded with {spec['name']} ({f['train'].shape[1]}-d) in {time.time() - t1:.0f}s")
        torch.save(FEAT, cache)
    torch.set_num_threads(HEAD_THREADS)

    # ---- assemble training rows: clean / flip / degraded / degraded+flip (4 views per train image)
    keys = [s["key"] for s in BACKBONES]
    tta = lambda f, k: 0.5 * (f[k] + f[k + "_flip"])
    Xtr = {b: torch.cat([FEAT[b]["train"], FEAT[b]["train_flip"], FEAT[b]["train_deg"], FEAT[b]["train_deg_flip"]]) for b in keys}
    Xva = {b: tta(FEAT[b], "val") for b in keys}
    Xte = {b: tta(FEAT[b], "test") for b in keys}
    Xte_noTTA = {b: FEAT[b]["test"] for b in keys}
    Xte_deg = {b: tta(FEAT[b], "test_deg") for b in keys}
    reps = 4
    ytr = np.concatenate([data["train"][3]] * reps); yva, yte = data["val"][3], data["test"][3]
    g_tr = [r["patient_id"] for r in sp["train"]] * reps
    g_te = [r["patient_id"] for r in sp["test"]]
    site = {k: np.array([r.get("site") or "A" for r in sp[k]]) for k in sp}
    site_tr = np.concatenate([site["train"]] * reps)

    # ---- metadata block (XGBoost DART), out-of-fold stacking grouped by patient
    meta_tr = np.concatenate([data["train"][2]] * reps)
    site_fix = len(set(site_tr)) > 1 and not a.no_site_fix
    meta_drop = 0.0
    if site_fix:
        has = {s_: np.isfinite(meta_tr[site_tr == s_, :9]).any(1).mean() for s_ in set(site_tr)}
        if max(has.values()) - min(has.values()) > 0.2:
            meta_drop = 0.5
        log(f"Multi-source fix: metadata coverage by site { {k: round(float(v), 2) for k, v in has.items()} } -> dropout {meta_drop}")
    mrng = np.random.default_rng(C.SEED)
    meta_tr_d = meta_dropout(meta_tr, meta_drop, mrng) if meta_drop else meta_tr
    meta_va_d = meta_dropout(data["val"][2], meta_drop, mrng) if meta_drop else data["val"][2]
    xgb = XGBMetaExtractor().fit(meta_tr_d, ytr)
    oof = np.zeros((len(ytr), 2), np.float32)
    for i_a, i_b in StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(meta_tr_d, ytr, g_tr):
        oof[i_b] = XGBMetaExtractor().fit(meta_tr_d[i_a], ytr[i_a]).transform(meta_tr_d[i_b])
    Mtr, Mva, Mte = torch.from_numpy(oof), torch.from_numpy(xgb.transform(meta_va_d)), torch.from_numpy(xgb.transform(data["test"][2]))
    meta_only = binary_report(yte, Mte[:, 1].numpy())
    log(f"Metadata-only XGB: test MCC {meta_only['mcc']:.3f} AUC {meta_only.get('auc', 0):.3f}")
    sample_p = site_balance_p(site_tr, ytr) if site_fix else None

    # ---- class-imbalance strategy, chosen on validation (paper encoder, 2 seeds each)
    log("Imbalance strategies on the paper encoder (selection on validation MCC)")
    imb, hists = [], {}
    for loss, name in [("bce", "Plain BCE (no handling)"), ("wbce", "Weighted BCE · paper eq. 1"),
                       ("focal", "Class-weighted focal loss"), ("balanced", "Class-balanced sampling"),
                       ("smote", "Feature-space SMOTE (synthetic minority)")]:
        vm, tm, tf, tb = [], [], [], []
        for sd in range(2):
            h, v, hist_ = fit_head((Xtr["mnv3"], Mtr, ytr), (Xva["mnv3"], Mva, yva), seed=sd, loss=loss, sample_p=sample_p)
            hists.setdefault(loss, hist_)
            p = sigmoid(predict_logits([h], Xte["mnv3"], Mte)[0]); r = binary_report(yte, p); ss = sens_spec(yte, p, 0.5)
            vm.append(v); tm.append(r["mcc"]); tf.append(r["f1"]); tb.append((ss["sensitivity"] + ss["specificity"]) / 2)
        imb.append(dict(key=loss, name=name, val_mcc=round(float(np.mean(vm)), 4), test_mcc=round(float(np.mean(tm)), 4),
                        test_mcc_sd=round(float(np.std(tm)), 4), test_f1=round(float(np.mean(tf)), 4), test_balanced_acc=round(float(np.mean(tb)), 4)))
        log(f"  {name:42s} val MCC {np.mean(vm):.3f} | test MCC {np.mean(tm):.3f}")
    loss = max(imb, key=lambda r: r["val_mcc"])["key"]

    # ---- bagged ensemble per encoder (+ concatenated-feature ensemble)
    def bag(Xt, Xv, K, tag):
        g = np.asarray(g_tr); uniq = np.unique(g); rows_ = {u: np.where(g == u)[0] for u in uniq}; heads = []
        for k in range(K):
            r_ = np.random.default_rng(100 + k)
            idx = np.concatenate([rows_[u] for u in r_.choice(uniq, len(uniq), replace=True)])
            h, vm, _ = fit_head((Xt, Mtr, ytr), (Xv, Mva, yva), seed=10 + k, loss=loss,
                                sample_idx=torch.from_numpy(idx), sample_p=sample_p)
            heads.append(h)
        log(f"  {tag}: {K} heads trained")
        return heads

    log(f"Bagged ensembles ({a.members} heads per encoder, loss = {loss})")
    HEADS = {b: bag(Xtr[b], Xva[b], a.members, b) for b in keys}
    cat = lambda D: torch.cat([D[b] for b in keys], 1)
    HEADS_CAT = bag(cat(Xtr), cat(Xva), a.members, "concat")

    def logits(combo, X, M):
        if combo == ("concat",):
            return predict_logits(HEADS_CAT, cat(X), M)
        return np.concatenate([predict_logits(HEADS[b], X[b], M) for b in combo])  # (sum K, N)

    combos = [c for n in range(1, len(keys) + 1) for c in itertools.combinations(keys, n)] + [("concat",)]
    cand = []
    for c in combos:
        pv, pt = sigmoid(logits(c, Xva, Mva).mean(0)), sigmoid(logits(c, Xte, Mte).mean(0))
        rv, rt = binary_report(yva, pv), binary_report(yte, pt)
        cand.append(dict(combo=list(c), name=" + ".join(next((s["name"].split(" ·")[0] for s in BACKBONES if s["key"] == k), "Concatenated features") for k in c),
                         val_auc=rv.get("auc"), val_mcc=rv["mcc"], test_auc=rt.get("auc"), test_mcc=rt["mcc"], test_acc=rt["accuracy"], test_f1=rt["f1"],
                         score=round((rv.get("auc", 0) + rv["mcc"]) / 2, 4)))
        log(f"  {cand[-1]['name']:45s} val AUC {rv.get('auc', 0):.3f} MCC {rv['mcc']:.3f} | test AUC {rt.get('auc', 0):.3f} MCC {rt['mcc']:.3f}")
    best = max(cand, key=lambda r: r["score"])
    chosen = tuple(best["combo"])
    log(f"Chosen on validation: {best['name']}")

    # ---- calibration, thresholds, uncertainty, conformal (validation only)
    Lv, Lt = logits(chosen, Xva, Mva), logits(chosen, Xte, Mte)
    T = fit_temperature(Lv.mean(0), yva)
    pv, pt = sigmoid(Lv.mean(0) / T), sigmoid(Lt.mean(0) / T)
    uv, ut = sigmoid(Lv).std(0), sigmoid(Lt).std(0)
    thr = choose_thresholds(yva, pv)
    unc_cut = float(np.quantile(uv, 0.85))
    q = conformal_fit(yva, pv)
    conf = conformal_report(yte, pt, q)
    log(f"T {T:.3f} | screen thr {thr['screen']:.3f} | conformal q {q} -> test coverage {conf['coverage']} "
        f"(OPMD {conf['coverage_opmd']}, benign {conf['coverage_benign']}), singletons {conf['singleton_rate']:.0%}")
    rep = binary_report(yte, pt)
    raw_t = sigmoid(Lt.mean(0))
    near = np.abs(pt - 0.5) < 0.1; indet = (ut > unc_cut) | near; keep = ~indet
    pt_noTTA = sigmoid(logits(chosen, Xte_noTTA, Mte).mean(0) / T)
    pt_deg = sigmoid(logits(chosen, Xte_deg, Mte).mean(0) / T)
    log(f"Final test: acc {rep['accuracy']:.3f} MCC {rep['mcc']:.3f} AUC {rep.get('auc', 0):.3f} | no-TTA AUC "
        f"{binary_report(yte, pt_noTTA).get('auc', 0):.3f} | degraded AUC {binary_report(yte, pt_deg).get('auc', 0):.3f}")

    # per-site test breakdown
    by_site = []
    for s_ in sorted(set(site["test"])):
        m_ = site["test"] == s_
        r_ = binary_report(yte[m_], pt[m_]) if len(set(yte[m_])) > 1 else None
        ss = sens_spec(yte[m_], pt[m_], 0.5)
        by_site.append(dict(site=s_, n=int(m_.sum()), opmd=int(yte[m_].sum()), accuracy=round(float(((pt[m_] >= 0.5) == yte[m_]).mean()), 4),
                            auc=r_.get("auc") if r_ else None, mcc=r_["mcc"] if r_ else None, sensitivity=ss["sensitivity"], specificity=ss["specificity"]))

    # ---- patient-grouped 5-fold CV + leave-one-site-out of the chosen configuration (1 head per encoder per fold)
    log("Cross-validation of the chosen configuration")
    enc = [b for b in (chosen if chosen != ("concat",) else keys)]
    Fall = {b: torch.cat([tta(FEAT[b], "train"), Xva[b], Xte[b]]) for b in keys}
    if chosen == ("concat",):
        Fall = {"concat": cat(Fall)}; enc = ["concat"]
    yall = np.concatenate([data["train"][3], yva, yte]); mall = np.concatenate([data["train"][2], data["val"][2], data["test"][2]])
    gall = np.array([r["patient_id"] for k in ("train", "val", "test") for r in sp[k]])
    sall = np.concatenate([site["train"], site["val"], site["test"]])
    oof_p = np.zeros(len(yall))

    def cv_run(tr_i, te_i):
        ug = np.unique(gall[tr_i]); rr = np.random.default_rng(0); rr.shuffle(ug); vset = set(ug[:max(1, len(ug) // 5)])
        vm_ = np.array([g in vset for g in gall[tr_i]]); itr, iva = tr_i[~vm_], tr_i[vm_]
        mtr = meta_dropout(mall[itr], meta_drop, np.random.default_rng(1)) if meta_drop else mall[itr]
        xg = XGBMetaExtractor().fit(mtr, yall[itr]); oo = np.zeros((len(itr), 2), np.float32)
        for i_a, i_b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(mtr, yall[itr], gall[itr]):
            oo[i_b] = XGBMetaExtractor().fit(mtr[i_a], yall[itr][i_a]).transform(mtr[i_b])
        Mt_, Mv_, Me_ = torch.from_numpy(oo), torch.from_numpy(xg.transform(mall[iva])), torch.from_numpy(xg.transform(mall[te_i]))
        sp_ = site_balance_p(sall[itr], yall[itr]) if site_fix else None
        L_ = []
        for b in enc:
            h, _, _ = fit_head((Fall[b][itr], Mt_, yall[itr]), (Fall[b][iva], Mv_, yall[iva]), seed=0, loss=loss, sample_p=sp_)
            L_.append(predict_logits([h], Fall[b][te_i], Me_)[0])
        return sigmoid(np.mean(L_, 0))

    folds = []
    for i, (tr_i, te_i) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(np.zeros(len(yall)), yall, gall)):
        p_ = cv_run(tr_i, te_i); oof_p[te_i] = p_; r_ = binary_report(yall[te_i], p_)
        folds.append(dict(fold=str(i + 1), n=int(len(te_i)), **{k: r_.get(k) for k in ("accuracy", "f1", "mcc", "auc")}))
        log(f"  fold {i + 1}: acc {r_['accuracy']:.3f} MCC {r_['mcc']:.3f} AUC {r_.get('auc', 0):.3f}")
    summary = {}
    for k in ("accuracy", "f1", "mcc", "auc"):
        v = np.array([f[k] for f in folds], float); half = 2.776 * v.std(ddof=1) / np.sqrt(len(v))
        summary[k] = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4), ci95=[round(float(v.mean() - half), 4), round(float(v.mean() + half), 4)])
    oof_site = []
    for s_ in sorted(set(sall)):
        m_ = sall == s_
        r_ = binary_report(yall[m_], oof_p[m_]) if len(set(yall[m_])) > 1 else {}
        oof_site.append(dict(site=s_, n=int(m_.sum()), opmd=int(yall[m_].sum()), auc=r_.get("auc"), mcc=r_.get("mcc"),
                             accuracy=round(float(((oof_p[m_] >= 0.5) == yall[m_]).mean()), 4)))
        log(f"  out-of-fold, {s_} only: n {m_.sum()} AUC {r_.get('auc')} MCC {r_.get('mcc')}")
    loso = []
    if len(set(sall)) > 1:
        for s_ in sorted(set(sall)):
            p_ = cv_run(np.where(sall != s_)[0], np.where(sall == s_)[0]); r_ = binary_report(yall[sall == s_], p_)
            loso.append(dict(fold=f"site {s_} held out", n=int((sall == s_).sum()), **{k: r_.get(k) for k in ("accuracy", "f1", "mcc", "auc")}))
            log(f"  LOSO {s_}: acc {r_['accuracy']:.3f} MCC {r_['mcc']:.3f} AUC {r_.get('auc', 0):.3f}")
    cv = dict(k=5, folds=folds, summary=summary, out_of_fold_by_site=oof_site, leave_one_site_out=loso or None,
              config=best["name"])

    # ---- attention head on the paper encoder's 7x7 maps (weak lesion localisation), clean views only
    torch.set_num_threads(ALL_THREADS)
    mb = load_backbone(BACKBONES[0])
    fm = {}
    with torch.no_grad():
        for k in ("train", "val", "test"):
            fm[k] = torch.cat([mb.forward_features(normalize(data[k][0][s:s + 64].float() / 255)) for s in range(0, len(data[k][0]), 64)])
    torch.set_num_threads(HEAD_THREADS)
    att_best, att_scores = None, []
    for sd in range(3):
        h, _, _ = fit_head((fm["train"], Mtr[:n_tr], data["train"][3]), (fm["val"], Mva, yva), seed=sd, loss=loss,
                           model_fn=lambda: AttentionFusionHead(fm["train"].shape[1]))
        r_ = binary_report(yte, sigmoid(predict_logits([h], fm["test"], Mte)[0])); att_scores.append(r_)
        if att_best is None or r_["mcc"] > att_best[0]["mcc"]:
            att_best = (r_, h)
    del fm

    # ---- save
    torch.save(dict(version=3, backbones=[s for s in BACKBONES if s["key"] in enc] if chosen != ("concat",) else BACKBONES,
                    combo=list(chosen), tta=["identity", "hflip"],
                    heads={b: [h.state_dict() for h in HEADS[b]] for b in keys if b in chosen} if chosen != ("concat",) else {"concat": [h.state_dict() for h in HEADS_CAT]},
                    dims={b: int(Xtr[b].shape[1]) for b in keys}, T=T, thresholds=thr, unc_cut=unc_cut, conformal=q, loss=loss),
               out / "advanced.pt")
    torch.save({"state": HEADS["mnv3"][0].state_dict(), "backbone_dim": int(Xtr["mnv3"].shape[1])}, out / "fusion_head.pt")
    torch.save({"state": att_best[1].state_dict(), "fmap_ch": att_best[1].proj[0].in_channels}, out / "attention_head.pt")
    for stale in ("ensemble.pt", "unet.pt"):
        (out / stale).unlink(missing_ok=True)
    (out / "segmentation.json").write_text(json.dumps({"enabled": False}))
    xgb.model.save_model(str(out / "xgb_meta.json"))

    samples_dir = out / "samples"; shutil.rmtree(samples_dir, ignore_errors=True); samples_dir.mkdir()
    rng = np.random.default_rng(7); samples = []
    for lab in (0, 1):
        for s_ in sorted(set(site["test"])):
            cands = [i for i, r in enumerate(sp["test"]) if r["label"] == lab and site["test"][i] == s_]
            for i in rng.choice(cands, size=min(3 if lab else 2, len(cands)), replace=False) if cands else []:
                r = sp["test"][int(i)]; sid = f"s{len(samples):02d}"
                Image.open(root / r["image"]).convert("RGB").save(samples_dir / f"{sid}.png")
                age = r.get("age") or ""
                samples.append(dict(id=sid, age=int(float(age)) if str(age).replace(".", "", 1).isdigit() else None,
                                    sex=r.get("sex") or "", smoking=r.get("smoking") or "", alcohol=r.get("alcohol") or "",
                                    betel=r.get("betel") or "", label=C.CLASSES[r["label"]], lesion=r.get("lesion", ""),
                                    site=s_, model_prob=float(pt[int(i)]), toluidine_blue="", salivary_biomarker=""))
    (samples_dir / "index.json").write_text(json.dumps(samples[:10], indent=1))

    strip = lambda r: {k: v for k, v in r.items() if k != "roc"}
    name_of = {s["key"]: s["name"] for s in BACKBONES}
    single = {b: binary_report(yte, sigmoid(predict_logits(HEADS[b], Xte[b], Mte).mean(0))) for b in keys}
    p_img_only = sigmoid(predict_logits(HEADS["mnv3"], Xte["mnv3"], torch.full_like(Mte, 0.5)).mean(0))
    metrics = dict(
        version=3,
        dataset=dict(name=root.name, synthetic=False, images=len(rows), patients=len({r["patient_id"] for s_ in sp.values() for r in s_}),
                     splits={k: dict(images=len(v), opmd=sum(r["label"] for r in v)) for k, v in sp.items()},
                     sites=sorted(set(sall)), leakage_audit=audit),
        encoder=dict(name=" + ".join(name_of.get(b, b) for b in chosen), pretrained=True, feature_dim=int(sum(Xtr[b].shape[1] for b in enc if b in Xtr)) if chosen != ("concat",) else int(cat(Xtr).shape[1])),
        segmentation=dict(history=[], best_val_dice=None, test_dice=None, test_loss=None, disabled=True),
        classifier=dict(test=rep, history=hists.get(loss, [])),
        ablations=[dict(name="Metadata only · XGBoost", key="meta", **strip(meta_only)),
                   dict(name="Image only · MobileNetV3 (neutral metadata)", key="img_raw", **strip(binary_report(yte, p_img_only)))]
                  + [dict(name=f"Early fusion · {name_of[b]}", key=f"early_{b}" if b != "mnv3" else "early", **strip(single[b])) for b in keys]
                  + [dict(name=f"Chosen ensemble · {best['name']}", key="final", **strip(rep))],
        advanced=dict(candidates=cand, chosen=best["name"], selection="mean of validation AUC and MCC; test shown for transparency only",
                      tta=dict(views=["identity", "horizontal flip"], test_auc_with=rep.get("auc"), test_auc_without=binary_report(yte, pt_noTTA).get("auc"),
                               test_mcc_with=rep["mcc"], test_mcc_without=binary_report(yte, pt_noTTA)["mcc"]),
                      conformal=conf, by_site=by_site,
                      robustness=dict(condition="moderate degradation chain (blur / noise / JPEG / low-res / lighting)",
                                      clean=strip(rep), degraded=strip(binary_report(yte, pt_deg))),
                      members=int(Lt.shape[0])),
        reliability=dict(
            imbalance=dict(results=imb, chosen=loss, note="Chosen on validation MCC; test numbers shown for transparency only."),
            ensemble=dict(members=int(Lt.shape[0]), loss=loss, temperature=round(T, 4), thresholds=thr, uncertainty_cut=round(unc_cut, 4),
                          test=rep, ci95=bootstrap_ci(yte, pt, g_te), member_mcc=[binary_report(yte, sigmoid(l))["mcc"] for l in Lt]),
            single=dict(test=strip(single["mnv3"]), ci95=bootstrap_ci(yte, sigmoid(predict_logits(HEADS["mnv3"][:1], Xte["mnv3"], Mte)[0]), g_te),
                        calibration=calib_stats(yte, sigmoid(predict_logits(HEADS["mnv3"][:1], Xte["mnv3"], Mte)[0]))),
            calibration=dict(before=calib_stats(yte, raw_t), after=calib_stats(yte, pt), val_before=calib_stats(yva, sigmoid(Lv.mean(0)))["ece"], val_after=calib_stats(yva, pv)["ece"]),
            operating_points=[dict(name="Default 0.5", **sens_spec(yte, pt, 0.5)),
                              dict(name="Screening (≥90% sens. on val)", **sens_spec(yte, pt, thr["screen"])),
                              dict(name="Balanced (Youden on val)", **sens_spec(yte, pt, thr["balanced"]))],
            uncertainty=dict(selective=selective(yte, pt, ut + 0.5 * (0.5 - np.abs(pt - 0.5)), 0.5), indeterminate_rate=round(float(indet.mean()), 4),
                             accuracy_confident=round(float(((pt[keep] >= 0.5) == yte[keep]).mean()), 4) if keep.any() else None,
                             accuracy_indeterminate=round(float(((pt[indet] >= 0.5) == yte[indet]).mean()), 4) if indet.any() else None,
                             error_auc=_err_auc(yte, pt, ut)),
            multi_source_fix=dict(enabled=site_fix, metadata_dropout=meta_drop)),
        cross_validation=cv,
        attention=dict(attention={k: round(float(np.mean([r.get(k, 0) for r in att_scores])), 4) for k in ("accuracy", "f1", "mcc", "auc")},
                       gap={k: single["mnv3"].get(k) for k in ("accuracy", "f1", "mcc", "auc")}, seeds=3, train_images=n_tr),
        clinical_markers=None,
        train_seconds=round(time.time() - t0, 1), trained_at=time.strftime("%Y-%m-%d %H:%M"),
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log(f"Done in {metrics['train_seconds']}s -> {out}")


if __name__ == "__main__":
    main()
