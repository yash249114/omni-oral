"""Inference pipeline: image + metadata -> P(OPMD), segmentation, ROI, Grad-CAM, SHAP."""
from __future__ import annotations

import base64
import io
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C
from .data import META_NAMES, encode_meta, extract_roi, normalize, to_tensor
from .models import AttentionFusionHead, FusionHead, UNet, XGBMetaExtractor, build_backbone
from .quality import gate


def _no_nan(o):
    """JSON has no NaN: unknown metadata values become null."""
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _no_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_no_nan(v) for v in o]
    return o


class UnusableImage(ValueError):
    def __init__(self, report: dict):
        super().__init__(report["message"] + " (" + ", ".join(report["issues"]) + ")")
        self.report = report


def _png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _heat(v: np.ndarray) -> np.ndarray:
    """Map [0,1] -> 'inferno-ish' RGB."""
    stops = np.array([[8, 6, 30], [86, 20, 125], [190, 45, 110], [250, 120, 40], [252, 240, 150]], np.float32)
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.clip(x.astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def _hot_box(v: np.ndarray, q: float = 0.6):
    """Bounding box of the largest connected region above q*max (4-connectivity flood fill on a
    28x28 grid, then scaled back)."""
    g = v.reshape(28, v.shape[0] // 28, 28, v.shape[1] // 28).mean((1, 3))
    on = g >= q * g.max()
    if not on.any():
        return None
    seen = np.zeros_like(on); best = []
    for sy, sx in zip(*np.nonzero(on)):
        if seen[sy, sx]:
            continue
        stack, comp = [(sy, sx)], []
        seen[sy, sx] = True
        while stack:
            y, x = stack.pop(); comp.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < 28 and 0 <= nx < 28 and on[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; stack.append((ny, nx))
        if len(comp) > len(best):
            best = comp
    ys, xs = zip(*best)
    k = v.shape[0] // 28
    return min(ys) * k, (max(ys) + 1) * k, min(xs) * k, (max(xs) + 1) * k


class _Ens:
    """Calibration / decision parameters of whatever ensemble is served."""

    def __init__(self, heads, T, thresholds, unc_cut, conformal=None):
        self.heads, self.T, self.thresholds, self.unc_cut, self.conformal = heads, T, thresholds, unc_cut, conformal


def _cam(fmap, grad, num_prefix=0):
    """Grad-CAM for a conv map (1,C,h,w) or ViT tokens (1,1+N,C) -> (224,224) in [0,1]."""
    if fmap.dim() == 3:
        t, g = fmap[:, num_prefix:], grad[:, num_prefix:]
        s = int(round(t.shape[1] ** 0.5))
        cam = F.relu((g.mean(1, keepdim=True) * t).sum(-1)).view(1, 1, s, s)
    else:
        cam = F.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


class Pipeline:
    def __init__(self):
        a = C.ARTIFACTS_DIR
        from .models import load_segmenter
        self.unet = load_segmenter(a)
        self.backbone, self.pretrained = build_backbone(True)   # paper encoder (also feeds the attention head)
        ck = torch.load(a / "fusion_head.pt", map_location="cpu")
        self.head = FusionHead(ck["backbone_dim"]); self.head.load_state_dict(ck["state"]); self.head.eval()
        self.single = self.head
        from xgboost import XGBClassifier
        self.xgb = XGBMetaExtractor(); self.xgb.model = XGBClassifier(); self.xgb.model.load_model(str(a / "xgb_meta.json"))
        self.version, self.tta, self.concat = 2, False, False
        if (a / "advanced.pt").exists():
            # v3: several encoders, each with a bagged head ensemble; flip TTA; conformal sets
            import timm
            b = torch.load(a / "advanced.pt", map_location="cpu", weights_only=False)
            self.version, self.tta = 3, "hflip" in b.get("tta", [])
            self.members, all_heads = [], []
            self.concat = b["combo"] == ["concat"]
            for spec in b["backbones"]:
                m = self.backbone if spec["timm"] == C.ENCODER_NAME else timm.create_model(spec["timm"], pretrained=True, num_classes=0, **spec["kw"]).eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                heads = []
                for st in b["heads"].get(spec["key"], []):
                    h = FusionHead(b["dims"][spec["key"]]); h.load_state_dict(st); h.eval(); heads.append(h)
                self.members.append((spec["name"], m, heads)); all_heads += heads
            if self.concat:
                dim = sum(b["dims"][s["key"]] for s in b["backbones"])
                for st in b["heads"]["concat"]:
                    h = FusionHead(dim); h.load_state_dict(st); h.eval(); all_heads.append(h)
            self.ens = _Ens(all_heads, b["T"], b["thresholds"], b["unc_cut"], b.get("conformal"))
        else:
            if (a / "ensemble.pt").exists():  # v2: calibrated bagged ensemble on the paper encoder
                e = torch.load(a / "ensemble.pt", map_location="cpu")
                heads = []
                for st in e["members"]:
                    h = FusionHead(e["backbone_dim"]); h.load_state_dict(st); h.eval(); heads.append(h)
                self.ens = _Ens(heads, e["T"], e["thresholds"], e["unc_cut"])
            else:
                self.ens = _Ens([self.head], 1.0, dict(screen=0.5, balanced=0.5), 1.0)
            self.members = [(C.ENCODER_NAME, self.backbone, self.ens.heads)]
        self.att = None
        if (a / "attention_head.pt").exists():
            c = torch.load(a / "attention_head.pt", map_location="cpu")
            self.att = AttentionFusionHead(c["fmap_ch"]); self.att.load_state_dict(c["state"]); self.att.eval()
        self.last_maps = {}

    # ---------------------------------------------------------- scoring helpers
    def _logits_from_feats(self, feats, mfeat):
        """feats: list of (N,D) per encoder -> (K,N) logits of every head."""
        if self.concat:
            f = torch.cat(feats, 1)
            return torch.stack([h(f, mfeat) for h in self.ens.heads])
        return torch.cat([torch.stack([h(f, mfeat) for h in heads]) for f, (_, _, heads) in zip(feats, self.members)])

    @torch.no_grad()
    def _prob_batch(self, x, mfeat):
        """Calibrated ensemble P(OPMD) for a batch of ROI tensors (N,3,224,224) in [0,1] (no TTA)."""
        xn = normalize(x)
        feats = [m(xn) for _, m, _ in self.members]
        L = self._logits_from_feats(feats, mfeat.expand(len(x), -1))
        return torch.sigmoid(L.mean(0) / self.ens.T).numpy()

    def occlusion(self, roi, mfeat, grid=5):
        """Model-agnostic occlusion sensitivity of the whole ensemble: blur one patch at a time and
        record how much P(OPMD) moves. Faithful by construction (it is what the model does)."""
        from torchvision.transforms.functional import gaussian_blur
        blurred = gaussian_blur(roi[None], 31, 12.0)[0]
        S = C.IMG_SIZE; patch = int(S / grid * 1.6); stride = (S - patch) / (grid - 1)
        batch, boxes = [], []
        for i in range(grid):
            for j in range(grid):
                y0, x0 = int(i * stride), int(j * stride)
                z = roi.clone(); z[:, y0:y0 + patch, x0:x0 + patch] = blurred[:, y0:y0 + patch, x0:x0 + patch]
                batch.append(z); boxes.append((y0, x0))
        base = float(self._prob_batch(roi[None], mfeat)[0])
        p = np.concatenate([self._prob_batch(torch.stack(batch[s:s + 25]), mfeat) for s in range(0, len(batch), 25)])
        sign = 1.0 if base >= 0.5 else -1.0
        acc, cnt = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
        for (y0, x0), pv in zip(boxes, p):
            acc[y0:y0 + patch, x0:x0 + patch] += max(sign * (base - pv), 0.0)
            cnt[y0:y0 + patch, x0:x0 + patch] += 1
        occ = acc / np.maximum(cnt, 1)
        occ = gaussian_blur(torch.from_numpy(occ)[None, None], 41, 14.0)[0, 0].numpy()   # patch grid -> smooth map
        peak = float(occ.max())
        return (occ / peak if peak > 1e-6 else occ), peak

    def predict(self, image: Image.Image, age, sex, smoking, alcohol, betel, toluidine_blue=None, salivary_biomarker=None,
                explain: bool = True) -> dict:
        t = {}
        t0 = time.perf_counter()
        # Quality gate: measure the upload, auto-correct fixable problems, refuse unusable ones
        image, quality = gate(image)
        t["quality"] = time.perf_counter() - t0
        if quality["status"] == "unusable":
            raise UnusableImage(quality)
        t0 = time.perf_counter()
        x = to_tensor(image)  # (3,224,224) in [0,1]
        # Block 1 — segmentation
        with torch.no_grad():
            xs = normalize(F.interpolate(x[None], (C.SEG_SIZE, C.SEG_SIZE), mode="bilinear", align_corners=False))
            pm = torch.sigmoid(self.unet(xs))
            pm = F.interpolate(pm, (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        mask = (pm > 0.5).float()
        roi = extract_roi(x, mask)
        t["segmentation"] = time.perf_counter() - t0

        # Block 3 — metadata
        t1 = time.perf_counter()
        mv = encode_meta(age, sex, smoking, alcohol, betel, toluidine_blue, salivary_biomarker)[None]
        mfeat = torch.from_numpy(self.xgb.transform(mv))
        contrib = self.xgb.contributions(mv)[0]
        t["metadata"] = time.perf_counter() - t1

        # Block 2 + 4 for every encoder, flip TTA, Grad-CAM per encoder (averaged)
        t2 = time.perf_counter()
        inp = normalize(roi)[None]
        views = torch.cat([inp, inp.flip(3)]) if self.tta else inp
        feats, fmaps, cams, per_enc = [], [], [], []
        for name, bb, heads in self.members:
            with torch.no_grad():
                fm_all = bb.forward_features(views)
            fmap = fm_all[:1].detach().requires_grad_(True)
            f = bb.forward_head(fmap)
            if self.tta:
                with torch.no_grad():
                    f_flip = bb.forward_head(fm_all[1:])
                f = 0.5 * (f + f_flip)
            feats.append(f); fmaps.append(fmap)
        L = self._logits_from_feats(feats, mfeat)[:, 0]          # (K,)
        L.mean().backward()
        for (name, bb, heads), fmap in zip(self.members, fmaps):
            if fmap.grad is not None and fmap.grad.abs().sum() > 0:
                cams.append(_cam(fmap.detach(), fmap.grad, getattr(bb, "num_prefix_tokens", 0)))
        cam = np.mean(cams, 0) if cams else np.zeros((C.IMG_SIZE, C.IMG_SIZE), np.float32)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        ens = self.ens
        L = L.detach().numpy().astype(np.float64)
        prob = float(1 / (1 + np.exp(-L.mean() / ens.T)))          # calibrated (temperature-scaled) probability
        prob_raw = float(1 / (1 + np.exp(-L.mean())))
        members = 1 / (1 + np.exp(-L))
        unc = float(members.std())
        if not self.concat:
            k = 0
            for name, _, heads in self.members:
                per_enc.append(dict(name=name, probability=round(float(1 / (1 + np.exp(-L[k:k + len(heads)].mean() / ens.T))), 4), heads=len(heads)))
                k += len(heads)
        fmap = None
        att_prob, att_map = None, None
        if self.att is not None:
            with torch.no_grad():
                pf = self.backbone.forward_features(inp)
                lo, a = self.att(pf, mfeat, return_att=True)
            att_prob = float(torch.sigmoid(lo).item())
            att_map = F.interpolate(a, (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
            att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min() + 1e-8)
        t["classification"] = time.perf_counter() - t2
        occ, occ_peak = None, None
        if explain:
            t3 = time.perf_counter()
            occ, occ_peak = self.occlusion(roi, mfeat)
            t["occlusion"] = time.perf_counter() - t3
        self.last_maps = dict(gradcam=cam, attention=att_map, occlusion=occ)

        # counterfactual modality probe: same image with neutral (population-average) metadata
        with torch.no_grad():
            neutral = torch.tensor([[0.5, 0.5]])
            p_img_only = float(torch.sigmoid(self._logits_from_feats([f.detach() for f in feats], neutral)).mean())
        # conformal prediction set (class-conditional split conformal, calibrated on validation)
        cset, conf_level = None, None
        if ens.conformal:
            q = {int(k): v for k, v in ens.conformal.items()}
            cset = [c for c, ok in (("Benign", prob <= q[0]), ("OPMD", 1 - prob <= q[1])) if ok]
            conf_level = 0.9

        img_np = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        roi_np = (roi.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        m_np = mask.numpy()
        overlay = img_np.astype(np.float32)
        tint = np.array([15, 155, 142], np.float32)
        overlay[m_np > 0] = overlay[m_np > 0] * 0.55 + tint * 0.45
        edge = (F.max_pool2d(mask[None, None], 5, 1, 2)[0, 0].numpy() - m_np) > 0
        overlay[edge] = [20, 184, 166]
        cam_rgb = _heat(cam).astype(np.float32)
        cam_overlay = (roi_np * 0.45 + cam_rgb * 0.55).astype(np.uint8)
        # weakly-supervised lesion localisation: box around the strongest evidence region
        srcs = [m_ for m_ in (cam, att_map, occ) if m_ is not None]
        box = _hot_box(np.mean(srcs, 0))
        lesion_np = roi_np.copy()
        if box is not None:
            y0, y1, x0, x1 = box
            dim = lesion_np.astype(np.float32) * 0.55
            dim[y0:y1, x0:x1] = lesion_np[y0:y1, x0:x1]
            lesion_np = dim.astype(np.uint8)
            for (a0, a1, b0, b1) in ((y0, y0 + 2, x0, x1), (y1 - 2, y1, x0, x1), (y0, y1, x0, x0 + 2), (y0, y1, x1 - 2, x1)):
                lesion_np[max(a0, 0):a1, max(b0, 0):b1] = [232, 85, 63]
        occ_overlay = None
        if occ is not None:
            occ_overlay = (roi_np * 0.45 + _heat(occ).astype(np.float32) * 0.55).astype(np.uint8)
        att_overlay = None
        if att_map is not None:
            att_overlay = (roi_np * 0.45 + _heat(att_map).astype(np.float32) * 0.55).astype(np.uint8)

        coverage = float(m_np.mean())
        if coverage < 0.03:  # U-Net found (almost) no oral cavity: likely wrong framing or unreadable photo
            quality["issues"].append("oral cavity not found")
            quality["status"] = "poor"
            quality["message"] = "No clear oral cavity was found. Result is low-confidence; retake with the mouth open and centred."
        band = "High" if prob >= 0.7 else "Elevated" if prob >= 0.5 else "Low" if prob < 0.3 else "Borderline"
        thr = ens.thresholds
        indeterminate = bool(unc > (ens.unc_cut or 1.0) or abs(prob - 0.5) < 0.1 or (cset is not None and len(cset) != 1))
        decision = "indeterminate" if indeterminate else "refer" if prob >= thr.get("screen", 0.5) else "routine"
        lo_, hi_ = float(np.clip(members.min(), 0, 1)), float(np.clip(members.max(), 0, 1))
        extra_contrib = []
        if mv.shape[1] > 9 and len(contrib) > 10:
            if not np.isnan(mv[0, 9]):
                extra_contrib.append(dict(feature=f"Toluidine blue · {toluidine_blue}", value=float(mv[0, 9]), contribution=float(contrib[9])))
            if not np.isnan(mv[0, 10]):
                extra_contrib.append(dict(feature=f"Salivary biomarker · {salivary_biomarker}", value=float(mv[0, 10]), contribution=float(contrib[10])))
        return _no_nan(dict(
            probability=prob,
            probability_uncalibrated=prob_raw,
            uncertainty=unc,
            member_probabilities=[round(float(v), 4) for v in members],
            ensemble_range=[lo_, hi_],
            decision=decision,
            thresholds=thr,
            attention_probability=att_prob,
            label=C.CLASSES[int(prob >= 0.5)],
            risk_band=band,
            image_only_probability=p_img_only,
            metadata_probability=float(mfeat[0, 1]),
            cavity_coverage=coverage,
            quality=quality,
            images=dict(input=_png(img_np), segmentation=_png(overlay.astype(np.uint8)),
                        mask=_png((m_np * 255).astype(np.uint8)), roi=_png(roi_np), gradcam=_png(cam_overlay),
                        lesion=_png(lesion_np), **({"attention": _png(att_overlay)} if att_overlay is not None else {}),
                        **({"occlusion": _png(occ_overlay)} if occ_overlay is not None else {})),
            conformal_set=cset, conformal_level=conf_level,
            encoders=per_enc, tta=["identity", "hflip"] if self.tta else ["identity"], model_version=self.version,
            occlusion_peak=occ_peak,
            # one-hot pairs are summed back into the clinical factor they encode
            metadata_contributions=[
                dict(feature=(f"Age {int(float(age))}" if str(age).replace(".", "", 1).isdigit() else "Age · unknown"), value=float(mv[0, 0]), contribution=float(contrib[0])),
                dict(feature=f"Sex · {sex or 'unknown'}", value=float(mv[0, 2]), contribution=float(contrib[1] + contrib[2])),
                dict(feature=f"Smoking · {smoking or 'unknown'}", value=float(mv[0, 4]), contribution=float(contrib[3] + contrib[4])),
                dict(feature=f"Alcohol · {alcohol or 'unknown'}", value=float(mv[0, 6]), contribution=float(contrib[5] + contrib[6])),
                dict(feature=f"Betel quid · {betel or 'unknown'}", value=float(mv[0, 8]), contribution=float(contrib[7] + contrib[8])),
            ] + extra_contrib,
            metadata_bias=float(contrib[-1]),
            timings_ms={k: round(v * 1000, 1) for k, v in t.items()},
            recommendation=(
                ("Image quality limits this result: retake the photo before acting on it. " if quality["status"] == "poor" else "") +
                ("The ensemble is uncertain about this case (members disagree or the score is borderline). "
                 "Do not rule out: refer for specialist examination." if decision == "indeterminate" else
                 "Refer for specialist examination and biopsy confirmation." if decision == "refer" else
                 "Low model suspicion. Routine review; re-screen if the lesion persists beyond 2 weeks.")),
        ))
