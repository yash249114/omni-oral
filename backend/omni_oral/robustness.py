"""Degraded test-set evaluation.

Builds low-quality versions of the (held-out, patient-level) test split and scores:
  * baseline   : the original clean-trained pipeline (artifacts/baseline_clean/)
  * baseline + quality gate
  * robust     : the degradation-augmented pipeline (artifacts/)
  * robust + quality gate  (= what the API serves)

    python -m omni_oral.robustness          # re-run on the current artifacts
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from PIL import Image

from . import config as C
from .degrade import OPS, SEVERITIES, apply_op, degrade
from .metrics import binary_report
from .models import FusionHead, UNet, XGBMetaExtractor, build_backbone
from .quality import gate

OP_NAMES = dict(blur="Gaussian blur", motion="Motion blur", noise="Sensor noise", jpeg="JPEG artifacts",
                lowres="Low resolution", lighting="Bad lighting")


def _log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def _load(dirpath):
    from xgboost import XGBClassifier
    unet = UNet(); unet.load_state_dict(torch.load(dirpath / "unet.pt", map_location="cpu")); unet.eval()
    ck = torch.load(dirpath / "fusion_head.pt", map_location="cpu")
    head = FusionHead(ck["backbone_dim"]); head.load_state_dict(ck["state"]); head.eval()
    xgb = XGBMetaExtractor(); xgb.model = XGBClassifier(); xgb.model.load_model(str(dirpath / "xgb_meta.json"))
    return unet, head, xgb


def _to_u8(ims):
    return torch.from_numpy(np.stack([np.asarray(i.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), np.uint8)
                                      for i in ims])).permute(0, 3, 1, 2).contiguous()


def evaluate(root, test_rows, clean_test) -> dict:
    from .train import encode, predict_masks
    imgs_u8, _, metas, ys = clean_test
    backbone, _ = build_backbone(True)
    models = {"baseline": _load(C.ARTIFACTS_DIR / "baseline_clean")} if (C.ARTIFACTS_DIR / "baseline_clean" / "unet.pt").exists() else {}
    models["robust"] = _load(C.ARTIFACTS_DIR)

    clean_pil = [Image.fromarray(imgs_u8[i].permute(1, 2, 0).numpy()) for i in range(len(imgs_u8))]
    conditions = [("clean", "Clean", "severity", lambda im, r: im)]
    conditions += [(s, s.capitalize(), "severity", (lambda s: lambda im, r: degrade(im, s, r))(s)) for s in SEVERITIES]
    conditions += [(f"severe_{o}", OP_NAMES[o], "op", (lambda o: lambda im, r: apply_op(im, o, "severe", r))(o)) for o in OPS]

    results, gate_stats = {}, {}
    for key, name, group, fn in conditions:
        rng = np.random.default_rng(1234)
        deg = [fn(im, rng) for im in clean_pil]
        gated = [gate(im) for im in deg]
        status = np.array([g[1]["status"] for g in gated])
        usable = status != "unusable"
        variants = {"raw": _to_u8(deg), "gated": _to_u8([g[0] for g in gated])}
        gate_stats[key] = dict(
            good=float((status == "good").mean()), enhanced=float((status == "enhanced").mean()),
            poor=float((status == "poor").mean()), unusable=float((~usable).mean()),
            mean_score=float(np.mean([g[1]["score"] for g in gated])))
        for mk, (unet, head, xgb) in models.items():
            mf = torch.from_numpy(xgb.transform(metas))
            for vk, u8 in variants.items():
                masks = predict_masks(unet, u8)
                with torch.no_grad():
                    p = torch.sigmoid(head(encode(backbone, u8, masks), mf)).numpy()
                cfg = mk if vk == "raw" else f"{mk}_gate"
                r = binary_report(ys, p)
                entry = {k: r[k] for k in ("accuracy", "f1", "mcc", "auc") if k in r}
                if vk == "gated":
                    ru = binary_report(ys[usable], p[usable]) if usable.sum() > 10 else r
                    entry["accuracy_usable"] = ru["accuracy"]; entry["f1_usable"] = ru["f1"]
                results.setdefault(cfg, {})[key] = entry
        _log(f"  [{name:>15}] " + "  ".join(f"{c} {results[c][key]['accuracy']:.3f}" for c in results)
             + f"  | flagged unusable {gate_stats[key]['unusable']:.0%}")

    configs = [dict(key=k, name=n) for k, n in (
        ("baseline", "Clean-trained (before)"), ("baseline_gate", "Clean-trained + quality gate"),
        ("robust", "Robust model"), ("robust_gate", "Robust + quality gate (served)")) if k in results]
    out = dict(test_images=int(len(ys)), configs=configs,
               conditions=[dict(key=k, name=n, group=g) for k, n, g, _ in conditions],
               results=results, gate=gate_stats)
    _write_report(out)
    return out


def _write_report(R):
    cols = [c["key"] for c in R["configs"]]
    lines = ["# Degraded test-set accuracy", "",
             f"Held-out patient-level test split, {R['test_images']} images, each degraded with a fixed seed. "
             "Severity rows apply a random chain of 1-4 degradations; the lower rows apply one degradation at severe strength. "
             "Synthetic data: this validates robustness of the pipeline, not clinical accuracy.", "",
             "| Condition | " + " | ".join(c["name"] for c in R["configs"]) + " | Flagged unusable | Acc. on usable |",
             "|---|" + "---|" * (len(cols) + 2)]
    for cnd in R["conditions"]:
        k = cnd["key"]
        row = [f"{R['results'][c][k]['accuracy']:.1%}" for c in cols]
        g = R["gate"][k]
        lines.append(f"| {cnd['name']} | " + " | ".join(row) + f" | {g['unusable']:.0%} | "
                     f"{R['results']['robust_gate'][k]['accuracy_usable']:.1%} |")
    (C.ARTIFACTS_DIR / "robustness_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    from .data import load_table, patient_split
    from .train import load_split
    root = C.DATA_DIR / "synthetic"
    sp = patient_split(load_table(root))
    R = evaluate(root, sp["test"], load_split(root, sp["test"]))
    p = C.ARTIFACTS_DIR / "metrics.json"
    m = json.loads(p.read_text()); m["robustness"] = R
    p.write_text(json.dumps(m, indent=1, default=float))


if __name__ == "__main__":
    main()
