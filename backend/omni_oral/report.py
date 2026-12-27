"""End-to-end test report for a trained model.

Runs every held-out test image through the *served* pipeline (quality gate -> segmentation ->
encoder -> XGBoost -> calibrated ensemble), exactly like /api/predict, and writes a markdown report
with overall, per-site and per-lesion-type results, confidence intervals, the decision policy
(refer / routine / indeterminate) and the cross-validation / leave-one-site-out numbers from training.

    python -m omni_oral.report --artifacts artifacts_real --data data/real
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default=None, help="report path (default: <artifacts>/test_report.md)")
    a = ap.parse_args()
    os.environ["OMNI_ARTIFACTS"] = str(Path(a.artifacts).resolve())
    from . import config as C
    C.ARTIFACTS_DIR = Path(a.artifacts).resolve()
    from .data import leak_free_split, load_table, patient_split
    from .inference import Pipeline, UnusableImage
    from .metrics import binary_report
    from .reliability import bootstrap_ci, calib_stats, sens_spec

    m = json.loads((C.ARTIFACTS_DIR / "metrics.json").read_text())
    root = Path(a.data)
    split_file = C.ARTIFACTS_DIR / "split.json"
    rows = (leak_free_split(load_table(root), root, split_file)[0] if split_file.exists() else patient_split(load_table(root)))["test"]
    P = Pipeline()
    y, p, dec, unc, rejected, t0 = [], [], [], [], 0, time.time()
    keep, conf_sets, point = [], [], {"gradcam": [], "occlusion": [], "attention": [], "random": [], "centre": [], "mass": {"gradcam": [], "occlusion": [], "area": []}}
    for r in rows:
        try:
            out = P.predict(Image.open(root / r["image"]).convert("RGB"), r.get("age") or None, r.get("sex") or "",
                            r.get("smoking") or "", r.get("alcohol") or "", r.get("betel") or "",
                            r.get("toluidine_blue") or None, r.get("salivary_biomarker") or None)
        except UnusableImage:
            rejected += 1
            continue
        conf_sets.append(out.get("conformal_set"))
        lm = r.get("lesion_mask")
        if lm and int(r["label"]) == 1 and (root / lm).exists() and out.get("cavity_coverage", 0) > 0.985:
            mk = np.asarray(Image.open(root / lm).convert("L").resize((224, 224), Image.NEAREST)) > 127
            if mk.any():
                from scipy.ndimage import binary_dilation
                tol = binary_dilation(mk, iterations=8)          # ~15 px pointing-game tolerance at 224 px
                for k_, mp in P.last_maps.items():
                    if mp is not None:
                        yy, xx = np.unravel_index(int(np.argmax(mp)), mp.shape)
                        point[k_].append(bool(tol[yy, xx]))
                        if k_ in point["mass"]:
                            point["mass"][k_].append(float(mp[mk].sum() / (mp.sum() + 1e-8)))
                point["random"].append(float(tol.mean())); point["centre"].append(bool(tol[112, 112]))
                point["mass"]["area"].append(float(mk.mean()))
        keep.append(r); y.append(int(r["label"])); p.append(out["probability"]); dec.append(out["decision"]); unc.append(out["uncertainty"])
    y, p, dec = np.array(y), np.array(p), np.array(dec)
    secs = (time.time() - t0) / max(len(rows), 1)
    rep = binary_report(y, p)
    ci = bootstrap_ci(y, p, [r["patient_id"] for r in keep])
    cal = calib_stats(y, p)
    thr = P.ens.thresholds

    L = [f"# Test report · `{C.ARTIFACTS_DIR.name}`", "",
         f"Data: `{root}` · held-out patient-level test split · {len(rows)} images "
         f"({len(set(r['patient_id'] for r in rows))} patients), {rejected} rejected by the quality gate as unusable. "
         f"Every image went through the full served pipeline ({secs * 1000:.0f} ms/image on CPU).", "",
         "## Overall", "",
         "| Metric | Value | 95 % CI (patient bootstrap) |", "|---|---|---|"]
    for k in ("accuracy", "f1", "mcc", "auc"):
        L.append(f"| {k.upper() if k != 'f1' else 'Macro F1'} | {rep.get(k, 0):.3f} | {ci.get(k, ['', ''])[0]}–{ci.get(k, ['', ''])[1]} |")
    L += ["", f"Calibration: ECE {cal['ece']:.3f}, Brier {cal['brier']:.3f}.", "",
          "| Operating point | Threshold | Sensitivity | Specificity | PPV | NPV |", "|---|---|---|---|---|---|"]
    for name, t in (("Default", 0.5), ("Screening (≥90 % sens. on validation)", thr["screen"]), ("Balanced (Youden)", thr["balanced"])):
        s = sens_spec(y, p, t)
        L.append(f"| {name} | {t:.2f} | {s['sensitivity']:.1%} | {s['specificity']:.1%} | {s['ppv']:.1%} | {s['npv']:.1%} |")
    L += ["", "## Decision policy as served", "", "| Decision | Cases | OPMD/OCA among them |", "|---|---|---|"]
    for d in ("refer", "indeterminate", "routine"):
        mk = dec == d
        L.append(f"| {d} | {mk.sum()} ({mk.mean():.0%}) | {y[mk].mean():.0%} |" if mk.any() else f"| {d} | 0 | – |")
    missed = int(((dec == "routine") & (y == 1)).sum())
    L += ["", f"OPMD/OCA cases sent to routine review (missed): **{missed} of {int(y.sum())}**.", ""]

    def breakdown(key, title):
        g = defaultdict(list)
        for i, r in enumerate(keep):
            g[r.get(key) or "-"].append(i)
        out = ["", f"## By {title}", "", "| Group | Images | OPMD share | Accuracy | Sensitivity | Specificity | AUC |", "|---|---|---|---|---|---|---|"]
        for k_, idx in sorted(g.items()):
            idx = np.array(idx)
            s = sens_spec(y[idx], p[idx], 0.5)
            auc = binary_report(y[idx], p[idx]).get("auc") if len(set(y[idx])) > 1 else None
            acc = float(((p[idx] >= 0.5) == y[idx]).mean())
            out.append(f"| {k_} | {len(idx)} | {y[idx].mean():.0%} | {acc:.1%} | "
                       f"{s['sensitivity']:.1%} | {s['specificity']:.1%} | {'%.3f' % auc if auc else '–'} |")
        return out
    L += breakdown("site", "source / site")
    L += breakdown("lesion", "lesion type")

    adv = m.get("advanced")
    if adv:
        L += ["", "## Encoder comparison (selection on validation only)", "",
              "| Encoders | Val AUC | Val MCC | Test AUC | Test MCC |", "|---|---|---|---|---|"]
        for c_ in adv["candidates"]:
            star = " **(served)**" if c_["name"] == adv["chosen"] else ""
            L.append(f"| {c_['name']}{star} | {c_['val_auc']:.3f} | {c_['val_mcc']:.3f} | {c_['test_auc']:.3f} | {c_['test_mcc']:.3f} |")
        tt = adv["tta"]
        L += ["", f"Flip test-time augmentation: test AUC {tt['test_auc_without']:.3f} → {tt['test_auc_with']:.3f}, "
                  f"MCC {tt['test_mcc_without']:.3f} → {tt['test_mcc_with']:.3f} (feature-level evaluation during training).", ""]
        rb = adv.get("robustness")
        if rb:
            L += [f"Robustness ({rb['condition']}, same test images): AUC {rb['clean'].get('auc', 0):.3f} clean → {rb['degraded'].get('auc', 0):.3f} degraded, "
                  f"accuracy {rb['clean']['accuracy']:.3f} → {rb['degraded']['accuracy']:.3f}.", ""]
    if any(c_ is not None for c_ in conf_sets):
        cs = [c_ or [] for c_ in conf_sets]
        lab = np.array(["OPMD" if v else "Benign" for v in y])
        cov = np.array([l_ in c_ for l_, c_ in zip(lab, cs)])
        size = np.array([len(c_) for c_ in cs])
        sg = size == 1
        L += ["", "## Conformal prediction sets (90 % target, class-conditional, calibrated on validation)", "",
              "| Measure | Value |", "|---|---|",
              f"| Coverage, all test images | {cov.mean():.1%} |",
              f"| Coverage, OPMD/OCA images | {cov[y == 1].mean():.1%} |",
              f"| Coverage, benign/normal images | {cov[y == 0].mean():.1%} |",
              f"| Single-class sets (decisive) | {sg.mean():.1%} |",
              f"| Both classes (not safe to rule out) | {(size == 2).mean():.1%} |",
              f"| Empty sets | {(size == 0).mean():.1%} |",
              f"| Accuracy on single-class sets | {(np.array([c_[0] for c_ in np.array(cs, dtype=object)[sg]]) == lab[sg]).mean():.1%} |" if sg.any() else "| Accuracy on single-class sets | – |"]
    if point["random"]:
        nl = len(point["random"])
        L += ["", f"## Explanation localisation ({nl} OPMD test photos with expert lesion masks)", "",
              "Pointing game: does the map's hottest pixel fall on the annotated lesion (±15 px)? Mass: share of the map inside the lesion.", "",
              "| Map | Pointing-game hit rate | Mass inside lesion |", "|---|---|---|"]
        for k_, name in (("gradcam", "Grad-CAM (encoder ensemble)"), ("occlusion", "Occlusion sensitivity (full ensemble)"), ("attention", "Attention pooling (paper encoder)")):
            if point[k_]:
                ms = point["mass"].get(k_)
                L.append(f"| {name} | {np.mean(point[k_]):.1%} | {np.mean(ms):.1%} |" if ms else f"| {name} | {np.mean(point[k_]):.1%} | – |")
        L += [f"| Random point (baseline) | {np.mean(point['random']):.1%} | {np.mean(point['mass']['area']):.1%} (lesion area) |",
              f"| Image centre (baseline) | {np.mean(point['centre']):.1%} | – |"]

    cv = m.get("cross_validation")
    if cv:
        L += ["", "## Cross-validation (from training)", "",
              "| Metric | Mean ± SD | 95 % CI |", "|---|---|---|"]
        for k in ("accuracy", "f1", "mcc", "auc"):
            v = cv["summary"][k]
            L.append(f"| {k} | {v['mean']:.3f} ± {v['sd']:.3f} | {v['ci95'][0]:.3f}–{v['ci95'][1]:.3f} |")
        if cv.get("leave_one_site_out"):
            L += ["", "Leave-one-site-out (train on the other sources, test on this one):", "",
                  "| Held-out source | Images | Accuracy | MCC | AUC |", "|---|---|---|---|---|"]
            for f in cv["leave_one_site_out"]:
                L.append(f"| {f['fold']} | {f['n']} | {f['accuracy']:.3f} | {f['mcc']:.3f} | {f['auc']:.3f} |")
        if cv.get("out_of_fold_by_site"):
            L += ["", "Out-of-fold predictions split by source (each image scored by a model that never saw it or its duplicates):", "",
                  "| Source | Images | OPMD | Accuracy | MCC | AUC |", "|---|---|---|---|---|---|"]
            for f in cv["out_of_fold_by_site"]:
                L.append(f"| {f['site']} | {f['n']} | {f['opmd']} | {f['accuracy']:.3f} | {f['mcc'] if f['mcc'] is not None else '–'} | {('%.3f' % f['auc']) if f['auc'] else '–'} |")
    au = m.get("dataset", {}).get("leakage_audit")
    if au:
        L += ["", "## Leakage audit", "",
              f"Perceptual-hash scan (dHash, ≤{au['threshold_bits']}/256 bits): {au['duplicate_pairs']} near-duplicate photo pairs filed under different "
              f"patient ids; {au['cross_split_pairs_in_naive_split']} of them straddled train/val/test in the previous split. They are now merged into one "
              f"group each ({au['patients_before']} ids → {au['groups_after']} groups) before splitting, and every split, CV fold and bootstrap respects the groups."]
    fix = m.get("reliability", {}).get("multi_source_fix")
    if fix:
        L += ["", f"Multi-source fix during training: {fix}."]
    L += ["", "> Research prototype, not a medical device. Results on public datasets are not a clinical validation."]
    out = Path(a.out) if a.out else C.ARTIFACTS_DIR / "test_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"acc {rep['accuracy']:.3f} F1 {rep['f1']:.3f} MCC {rep['mcc']:.3f} AUC {rep.get('auc', 0):.3f} | missed {missed}/{int(y.sum())} -> {out}")


if __name__ == "__main__":
    main()
