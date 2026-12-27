"""Reliability layer added on top of the paper's pipeline (addresses Sec. III-C limitations).

  * class-imbalance handling, compared head-to-head: the paper's weighted BCE, plain BCE, focal loss,
    class-balanced sampling, and feature-space SMOTE (synthetic minority samples; a cheap stand-in for
    the GAN-based synthetic data the paper proposes)
  * bagged deep ensemble (patient-level bootstrap) -> mean prediction + epistemic uncertainty
  * temperature scaling on the validation split -> calibrated probabilities (ECE, Brier, reliability)
  * clinically chosen operating points (screening threshold at >= 90 % sensitivity, Youden) and an
    "indeterminate -> refer" band for uncertain cases (selective prediction)
  * patient-cluster bootstrap 95 % confidence intervals on every test metric
  * patient-grouped k-fold cross-validation (all data used for evaluation, variance reported)
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .metrics import binary_report
from .models import FusionHead, XGBMetaExtractor, focal_bce, weighted_bce


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ head training
def _smote(X, M, y, rng, k=5):
    """Feature-space SMOTE: interpolate between a minority sample and one of its k nearest minority
    neighbours (cosine distance in encoder space) until the classes are balanced."""
    cls, cnt = np.unique(y, return_counts=True)
    if len(cls) < 2 or cnt[0] == cnt[1]:
        return X, M, y
    mino = cls[np.argmin(cnt)]
    idx = np.where(y == mino)[0]
    need = int(cnt.max() - cnt.min())
    Z = F.normalize(X[idx].flatten(1), dim=1)
    nn_idx = (Z @ Z.T).topk(min(k + 1, len(idx)), dim=1).indices[:, 1:].numpy()
    a = rng.integers(0, len(idx), need)
    b = nn_idx[a, rng.integers(0, nn_idx.shape[1], need)]
    lam = torch.from_numpy(rng.random(need).astype(np.float32))
    shape = (-1,) + (1,) * (X.dim() - 1)
    Xn = X[idx[a]] + lam.view(shape) * (X[idx[b]] - X[idx[a]])
    Mn = M[idx[a]] + lam.view(-1, 1) * (M[idx[b]] - M[idx[a]])
    return torch.cat([X, Xn]), torch.cat([M, Mn]), np.concatenate([y, np.full(need, mino)])


def fit_head(tr, va, *, seed=0, loss="wbce", use_img=True, use_meta=True, model_fn=None,
             epochs=C.CLS_EPOCHS, patience=40, sample_idx=None, sample_p=None):
    """Train one Block-2-proj/3-FC/4 head. tr/va = (X, M, y). `sample_idx` = bootstrap indices.
    loss: wbce (paper eq. 1) | bce | focal | balanced (class-balanced sampling) | smote.
    Returns (head, best val MCC, history)."""
    torch.manual_seed(C.SEED + seed)
    rng = np.random.default_rng(C.SEED + seed)
    X, M, y = tr
    if sample_idx is not None:
        X, M, y = X[sample_idx], M[sample_idx], y[sample_idx]
        if sample_p is not None:
            sample_p = np.asarray(sample_p)[np.asarray(sample_idx)]
    if loss == "smote":
        sample_p = None
        X, M, y = _smote(X, M, y, rng)
    Xv, Mv, yv = va
    head = model_fn() if model_fn else FusionHead(X.shape[1], use_img=use_img, use_meta=use_meta)
    opt = torch.optim.AdamW(head.parameters(), lr=C.CLS_LR, weight_decay=C.CLS_WD)
    n = len(y)
    npos, nneg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    w_pos, w_neg = (n / (2 * npos), n / (2 * nneg)) if loss in ("wbce", "focal") else (1.0, 1.0)
    p_sample = np.where(y == 1, 0.5 / npos, 0.5 / nneg) if loss == "balanced" else None
    if sample_p is not None:  # site x label balancing (overrides class balancing)
        p_sample = np.asarray(sample_p, np.float64) / np.sum(sample_p)
    yt = torch.tensor(y, dtype=torch.float32)
    best, best_state, bad, hist = -2.0, None, 0, []
    for ep in range(epochs):
        head.train()
        order = torch.from_numpy(rng.choice(n, n, p=p_sample)) if p_sample is not None else torch.randperm(n)
        L = 0.0
        for s in range(0, n, C.CLS_BATCH):
            i = order[s:s + C.CLS_BATCH]
            lo = head(X[i], M[i])
            l = focal_bce(lo, yt[i], w_pos, w_neg) if loss == "focal" else weighted_bce(lo, yt[i], w_pos, w_neg)
            opt.zero_grad(); l.backward(); opt.step(); L += l.item() * len(i)
        pv = predict_logits([head], Xv, Mv)[0]
        r = binary_report(yv, sigmoid(pv))
        hist.append(dict(epoch=ep + 1, train_loss=L / n, val_f1=r["f1"], val_mcc=r["mcc"], val_acc=r["accuracy"]))
        if r["mcc"] > best + 1e-4:
            best, bad = r["mcc"], 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    return head, best, hist


@torch.no_grad()
def predict_logits(heads, X, M, bs=512):
    out = []
    for h in heads:
        h.eval()
        out.append(torch.cat([h(X[s:s + bs], M[s:s + bs]) for s in range(0, len(X), bs)]).numpy())
    return np.stack(out)  # (K, N)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, np.float64), -50, 50)))


# ------------------------------------------------------------------ calibration & uncertainty
def fit_temperature(logit, y):
    """Temperature scaling (Guo et al. 2017): one scalar T minimising validation NLL."""
    z = torch.tensor(logit, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(z / logT.exp(), t)
        l.backward()
        return l
    opt.step(closure)
    return float(np.clip(logT.exp().item(), 0.05, 20))


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability_curve(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    out, edges = [], np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.sum() >= 3:
            out.append(dict(conf=float(p[m].mean()), acc=float(y[m].mean()), n=int(m.sum())))
    return out


def calib_stats(y, p):
    return dict(ece=round(ece(y, p), 4), brier=round(float(np.mean((np.asarray(p) - np.asarray(y)) ** 2)), 4),
                nll=round(float(-np.mean(np.asarray(y) * np.log(np.clip(p, 1e-7, 1)) +
                                         (1 - np.asarray(y)) * np.log(np.clip(1 - np.asarray(p), 1e-7, 1)))), 4),
                curve=reliability_curve(y, p))


def choose_thresholds(y, p, target_sens=0.90):
    """Screening operating point = highest threshold that still reaches `target_sens` on validation;
    balanced point = Youden's J."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.clip(thr, 0, 1)
    ok = np.where(tpr >= target_sens)[0]
    screen = float(thr[ok[0]]) if len(ok) else 0.5
    youden = float(thr[np.argmax(tpr - fpr)])
    return dict(screen=round(screen, 4), balanced=round(youden, 4), target_sensitivity=target_sens)


def sens_spec(y, p, thr):
    y, yhat = np.asarray(y), (np.asarray(p) >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    tn = ((yhat == 0) & (y == 0)).sum(); fp = ((yhat == 1) & (y == 0)).sum()
    return dict(threshold=round(float(thr), 4), sensitivity=round(tp / max(tp + fn, 1), 4),
                specificity=round(tn / max(tn + fp, 1), 4), ppv=round(tp / max(tp + fp, 1), 4),
                npv=round(tn / max(tn + fn, 1), 4))


def selective(y, p, unc, thr, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Risk-coverage: abstain (refer) on the most uncertain cases first; metrics on the rest."""
    order = np.argsort(unc)
    out = []
    for c in coverages:
        keep = order[:max(int(round(c * len(y))), 2)]
        r = binary_report(np.asarray(y)[keep], np.asarray(p)[keep], thr)
        out.append(dict(coverage=c, accuracy=r["accuracy"], mcc=r["mcc"], f1=r["f1"], n=int(len(keep))))
    return out


# ------------------------------------------------------------------ confidence intervals
def bootstrap_ci(y, p, groups, thr=0.5, n=1000, seed=0):
    """Patient-cluster bootstrap (resample patients, keep all their images) 95 % CIs."""
    rng = np.random.default_rng(seed)
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(groups)
    uniq = np.unique(g)
    rows = {u: np.where(g == u)[0] for u in uniq}
    keys = ["accuracy", "f1", "mcc", "auc"]
    vals = {k: [] for k in keys + ["sensitivity", "specificity"]}
    for _ in range(n):
        idx = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        r = binary_report(y[idx], p[idx], thr)
        for k in keys:
            vals[k].append(r.get(k, np.nan))
        ss = sens_spec(y[idx], p[idx], thr)
        vals["sensitivity"].append(ss["sensitivity"]); vals["specificity"].append(ss["specificity"])
    return {k: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
            for k, v in vals.items() if v}


# ------------------------------------------------------------------ ensemble
class Ensemble:
    def __init__(self, heads, T=1.0, thresholds=None, unc_cut=None):
        self.heads, self.T = heads, T
        self.thresholds = thresholds or dict(screen=0.5, balanced=0.5)
        self.unc_cut = unc_cut

    def predict(self, X, M):
        L = predict_logits(self.heads, X, M)                 # (K, N)
        p_cal = sigmoid(L.mean(0) / self.T)                   # calibrated ensemble probability
        p_mem = sigmoid(L)                                    # member probabilities
        return p_cal, p_mem.std(0), p_mem

    def state(self):
        return dict(members=[h.state_dict() for h in self.heads], T=self.T, thresholds=self.thresholds,
                    unc_cut=self.unc_cut, backbone_dim=self.heads[0].img_proj.in_features)


def site_balance_p(sites, y, floor=30):
    """Sampling probabilities that flatten the (site, label) table with inverse-sqrt frequency, so a
    source that is almost all one class cannot be learnt as a shortcut for that class. The floor
    stops a handful of rare-cell images from being replayed hundreds of times."""
    sites, y = np.asarray(sites), np.asarray(y)
    keys = np.array([f"{s}|{l}" for s, l in zip(sites, y)])
    cnt = {k: (keys == k).sum() for k in set(keys)}
    return np.array([1 / np.sqrt(max(cnt[k], floor)) for k in keys])


def meta_dropout(meta, p, rng):
    """Blank the metadata of a random fraction of rows (NaN = missing). When only some sources have
    metadata, 'missing' would otherwise identify the source, and through it the label."""
    meta = meta.copy()
    m = rng.random(len(meta)) < p
    meta[m] = np.nan
    return meta


def bagged_ensemble(tr, va, groups, K=7, loss="wbce", sample_p=None):
    """K heads, each trained on a patient-level bootstrap resample (bagging) with its own seed."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    rows = {u: np.where(g == u)[0] for u in uniq}
    heads = []
    for k in range(K):
        rng = np.random.default_rng(100 + k)
        idx = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        h, vm, _ = fit_head(tr, va, seed=10 + k, loss=loss, sample_idx=torch.from_numpy(idx), sample_p=sample_p)
        heads.append(h)
        log(f"    member {k + 1}/{K}: val MCC {vm:.3f}")
    return heads


def build(FS, M, ys, groups, test_groups, best_single_p=None, K=7, sample_p=None):
    """Imbalance comparison -> loss choice (on validation) -> bagged ensemble -> calibration ->
    operating points -> uncertainty band -> test metrics with CIs."""
    tr, va, te = [(FS[i], M[i], ys[i]) for i in range(3)]
    out = {}

    # 1. imbalance-handling comparison (3 seeds each, selection on validation MCC only)
    log("Reliability: class-imbalance strategies (3 seeds each)")
    imb = []
    for loss, name in [("bce", "Plain BCE (no handling)"), ("wbce", "Weighted BCE · paper eq. 1"),
                       ("focal", "Class-weighted focal loss"), ("balanced", "Class-balanced sampling"),
                       ("smote", "Feature-space SMOTE (synthetic minority)")]:
        vms, tms, tf1, tbal = [], [], [], []
        for sd in range(3):
            h, vm, _ = fit_head(tr, va, seed=sd, loss=loss, sample_p=sample_p)
            p = sigmoid(predict_logits([h], te[0], te[1])[0])
            r = binary_report(te[2], p)
            ss = sens_spec(te[2], p, 0.5)
            vms.append(vm); tms.append(r["mcc"]); tf1.append(r["f1"]); tbal.append((ss["sensitivity"] + ss["specificity"]) / 2)
        imb.append(dict(key=loss, name=name, val_mcc=round(float(np.mean(vms)), 4), test_mcc=round(float(np.mean(tms)), 4),
                        test_mcc_sd=round(float(np.std(tms)), 4), test_f1=round(float(np.mean(tf1)), 4),
                        test_balanced_acc=round(float(np.mean(tbal)), 4)))
        log(f"  {name:42s} val MCC {np.mean(vms):.3f} | test MCC {np.mean(tms):.3f} ± {np.std(tms):.3f}")
    chosen = max(imb, key=lambda r: r["val_mcc"])["key"]
    out["imbalance"] = dict(results=imb, chosen=chosen,
                            note="Chosen on validation MCC; test numbers shown for transparency only.")

    # 2. bagged ensemble with the chosen loss
    log(f"Reliability: bagged ensemble of {K} heads (loss = {chosen})")
    heads = bagged_ensemble(tr, va, groups, K=K, loss=chosen, sample_p=sample_p)
    ens = Ensemble(heads)
    Lv = predict_logits(heads, va[0], va[1])
    raw_v = sigmoid(Lv.mean(0))
    ens.T = fit_temperature(Lv.mean(0), va[2])
    pv, uv, _ = ens.predict(va[0], va[1])
    ens.thresholds = choose_thresholds(va[2], pv)
    ens.unc_cut = float(np.quantile(uv, 0.85))  # top-15 % most uncertain validation cases -> "indeterminate"
    log(f"  temperature T = {ens.T:.3f} | screening thr {ens.thresholds['screen']:.3f} | Youden thr {ens.thresholds['balanced']:.3f}")

    pt, ut, pm = ens.predict(te[0], te[1])
    raw_t = sigmoid(predict_logits(heads, te[0], te[1]).mean(0))
    rep = binary_report(te[2], pt)
    out["ensemble"] = dict(members=K, loss=chosen, temperature=round(ens.T, 4), thresholds=ens.thresholds,
                           uncertainty_cut=round(ens.unc_cut, 4), test=rep,
                           ci95=bootstrap_ci(te[2], pt, test_groups),
                           member_mcc=[binary_report(te[2], pm[k])["mcc"] for k in range(K)])
    if best_single_p is not None:
        out["single"] = dict(test={k: v for k, v in binary_report(te[2], best_single_p).items() if k != "roc"},
                             ci95=bootstrap_ci(te[2], best_single_p, test_groups),
                             calibration=calib_stats(te[2], best_single_p))
    out["calibration"] = dict(before=calib_stats(te[2], raw_t), after=calib_stats(te[2], pt),
                              val_before=calib_stats(va[2], raw_v)["ece"], val_after=calib_stats(va[2], pv)["ece"])
    out["operating_points"] = [dict(name="Default 0.5", **sens_spec(te[2], pt, 0.5)),
                               dict(name=f"Screening (≥{int(ens.thresholds['target_sensitivity'] * 100)}% sens. on val)",
                                    **sens_spec(te[2], pt, ens.thresholds["screen"])),
                               dict(name="Balanced (Youden on val)", **sens_spec(te[2], pt, ens.thresholds["balanced"]))]
    near = np.abs(pt - 0.5) < 0.1
    indet = (ut > ens.unc_cut) | near
    keep = ~indet
    out["uncertainty"] = dict(
        selective=selective(te[2], pt, ut + 0.5 * (0.5 - np.abs(pt - 0.5)), 0.5),
        indeterminate_rate=round(float(indet.mean()), 4),
        accuracy_confident=round(float(((pt[keep] >= 0.5) == te[2][keep]).mean()), 4) if keep.any() else None,
        accuracy_indeterminate=round(float(((pt[indet] >= 0.5) == te[2][indet]).mean()), 4) if indet.any() else None,
        error_auc=_err_auc(te[2], pt, ut))
    c = out["calibration"]
    log(f"  ensemble test MCC {rep['mcc']:.3f} AUC {rep.get('auc', 0):.3f} | ECE {c['before']['ece']:.3f} -> {c['after']['ece']:.3f} "
        f"| indeterminate {indet.mean():.1%}: acc confident {out['uncertainty']['accuracy_confident']} vs flagged {out['uncertainty']['accuracy_indeterminate']}")
    return ens, out


def _err_auc(y, p, u):
    """How well the uncertainty ranks the model's own mistakes (0.5 = useless)."""
    from sklearn.metrics import roc_auc_score
    err = ((p >= 0.5).astype(int) != np.asarray(y)).astype(int)
    if err.min() == err.max():
        return None
    return round(float(roc_auc_score(err, u)), 4)


# ------------------------------------------------------------------ cross-validation
def cross_validate(F_all, meta_all, y_all, groups, sites=None, k=5, site_fix=False, meta_drop=0.0):
    """Patient-grouped, label-stratified k-fold CV of Blocks 3+4 on frozen features (all patients are
    tested exactly once). With >1 site, adds leave-one-site-out folds."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    y_all = np.asarray(y_all); groups = np.asarray(groups)
    sites = np.asarray(sites) if sites is not None else None
    folds = []

    def run(tr_idx, te_idx, name):
        # inner patient-level split of the training fold for early stopping
        gtr = groups[tr_idx]
        ug = np.unique(gtr); rng = np.random.default_rng(0); rng.shuffle(ug)
        vset = set(ug[: max(1, len(ug) // 5)])
        va_m = np.array([g in vset for g in gtr])
        itr, iva = tr_idx[~va_m], tr_idx[va_m]
        mtr = meta_dropout(meta_all[itr], meta_drop, np.random.default_rng(1)) if meta_drop else meta_all[itr]
        xgb = XGBMetaExtractor().fit(mtr, y_all[itr])
        oof = np.zeros((len(itr), 2), np.float32)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(mtr, y_all[itr]):
            oof[b] = XGBMetaExtractor().fit(mtr[a], y_all[itr][a]).transform(mtr[b])
        Mtr, Mva, Mte = torch.from_numpy(oof), torch.from_numpy(xgb.transform(meta_all[iva])), torch.from_numpy(xgb.transform(meta_all[te_idx]))
        sp = site_balance_p(sites[itr], y_all[itr]) if (site_fix and sites is not None) else None
        h, _, _ = fit_head((F_all[itr], Mtr, y_all[itr]), (F_all[iva], Mva, y_all[iva]), seed=0, sample_p=sp)
        p = sigmoid(predict_logits([h], F_all[te_idx], Mte)[0])
        r = binary_report(y_all[te_idx], p)
        folds.append(dict(fold=name, n=int(len(te_idx)), **{m: r.get(m) for m in ("accuracy", "f1", "mcc", "auc")}))
        log(f"  fold {name}: n {len(te_idx)} acc {r['accuracy']:.3f} F1 {r['f1']:.3f} MCC {r['mcc']:.3f} AUC {r.get('auc', 0):.3f}")

    log(f"Reliability: {k}-fold patient-grouped cross-validation on {len(y_all)} images")
    for i, (a, b) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=C.SEED).split(np.zeros(len(y_all)), y_all, groups)):
        run(a, b, str(i + 1))
    summary = {}
    for m in ("accuracy", "f1", "mcc", "auc"):
        v = np.array([f[m] for f in folds], float)
        half = 2.776 * v.std(ddof=1) / math.sqrt(len(v))  # t(0.975, 4)
        summary[m] = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                          ci95=[round(float(v.mean() - half), 4), round(float(v.mean() + half), 4)])
    out = dict(k=k, folds=folds, summary=summary)
    if sites is not None and len(set(sites)) > 1:
        sites = np.asarray(sites); loso = []
        for s in sorted(set(sites)):
            before = len(folds)
            run(np.where(sites != s)[0], np.where(sites == s)[0], f"site {s} held out")
            loso.append(folds.pop(before))
        out["leave_one_site_out"] = loso
    return out
