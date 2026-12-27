r"""Smoke + unit tests.  Run from backend/:  .venv\Scripts\python -m pytest -q"""
import csv
import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

from omni_oral import config as C
from omni_oral.data import encode_meta, load_table, parse_label, patient_split
from omni_oral.reliability import ece, fit_temperature, site_balance_p


def test_encode_meta_handles_missing_and_markers():
    v = encode_meta(50, "Male", "Yes", "", None, "Positive", "")
    assert v.shape == (11,)
    assert v[2] == 1 and v[4] == 1          # male, smoker
    assert np.isnan(v[5]) and np.isnan(v[7])  # unknown alcohol / betel
    assert v[9] == 1 and np.isnan(v[10])      # toluidine blue positive, biomarker not measured
    assert np.isnan(encode_meta(None, "", "", "", "")[0])


@pytest.mark.parametrize("raw,lab", [("OPMD", 1), ("oca", 1), ("Leukoplakia", 1), ("benign", 0), ("Normal", 0), ("0", 0)])
def test_parse_label(raw, lab):
    assert parse_label(raw) == lab


def test_load_table_aliases_and_split(tmp_path):
    rows = [dict(file=f"i{i}.png", subject_id=f"S{i // 2}", gender="F", tobacco="no", diagnosis="opmd" if i % 3 else "benign",
                 hospital="A" if i < 20 else "B") for i in range(40)]
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    t = load_table(tmp_path)
    assert len(t) == 40 and {"image", "patient_id", "site", "sex", "smoking", "label"} <= set(t[0])
    sp = patient_split(t)
    pats = [{r["patient_id"] for r in sp[k]} for k in ("train", "val", "test")]
    assert not (pats[0] & pats[1] or pats[0] & pats[2] or pats[1] & pats[2])   # no patient leaks across splits
    ho = patient_split(t, holdout_site="B")
    assert {r["site"] for r in ho["test"]} == {"B"}


def test_folder_layout(tmp_path):
    for c in ("benign", "opmd"):
        (tmp_path / c).mkdir()
        Image.new("RGB", (32, 32)).save(tmp_path / c / "a.png")
    t = load_table(tmp_path)
    assert sorted(r["label"] for r in t) == [0, 1]


def test_site_balance_downweights_dominant_cells():
    p = site_balance_p(["A"] * 300 + ["B"] * 30, [1] * 300 + [0] * 30)
    assert p[-1] > p[0]


def test_temperature_scaling_reduces_ece():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    logit = (y * 2 - 1) * 1.0 + rng.normal(0, 1, 2000)
    over = logit * 4                               # an over-confident model
    T = fit_temperature(over, y)
    assert T > 1.5
    assert ece(y, 1 / (1 + np.exp(-over / T))) < ece(y, 1 / (1 + np.exp(-over)))


needs_model = pytest.mark.skipif(not (C.ARTIFACTS_DIR / "fusion_head.pt").exists(), reason="no trained model")


@needs_model
def test_api_end_to_end():
    from fastapi.testclient import TestClient
    from app import app
    with TestClient(app) as c:
        assert c.get("/api/health").json()["model_loaded"]
        m = c.get("/api/metrics").json()
        assert "classifier" in m
        s = c.get("/api/samples").json()[0]
        img = c.get(f"/api/samples/{s['id']}.png").content
        r = c.post("/api/predict", files={"image": ("x.png", img, "image/png")},
                   data={"age": "55", "sex": "Male", "smoking": "Yes", "toluidine_blue": "Positive"}).json()
        assert 0 <= r["probability"] <= 1 and r["decision"] in {"refer", "routine", "indeterminate"}
        assert len(r["member_probabilities"]) >= 1 and "gradcam" in r["images"]
        r2 = c.post("/api/predict", files={"image": ("x.png", img, "image/png")}, data={}).json()  # no metadata at all
        assert 0 <= r2["probability"] <= 1
        buf = io.BytesIO(); Image.new("RGB", (300, 300)).save(buf, "PNG")
        assert c.post("/api/predict", files={"image": ("b.png", buf.getvalue(), "image/png")}, data={"age": "40"}).status_code == 422
        assert c.post("/api/predict", files={"image": ("x.png", img, "image/png")}, data={"age": "abc"}).status_code == 400
        assert set(r["images"]) >= {"input", "gradcam", "lesion"}
        if r.get("model_version") == 3:
            assert r["conformal_set"] is not None and set(r["conformal_set"]) <= {"Benign", "OPMD"}
            assert "occlusion" in r["images"] and len(r["encoders"]) >= 1
        pdf = c.post("/api/report", json=dict(result=r, meta=dict(age=55), case_id="T1"))
        assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
        assert c.post("/api/report", json=dict(result={})).status_code == 400


# ---------------------------------------------------------------- v3 additions
def test_conformal_class_conditional_coverage():
    from omni_oral.advanced import conformal_fit, conformal_sets
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    p = np.clip(0.5 + (y - 0.5) * 0.5 + rng.normal(0, 0.25, 4000), 0, 1)
    cal, te = slice(0, 2000), slice(2000, None)
    q = conformal_fit(y[cal], p[cal], alpha=0.1)
    h0, h1 = conformal_sets(p[te], q)
    cover = np.where(y[te] == 1, h1, h0)
    for c in (0, 1):   # Mondrian guarantee holds per class, not only on average
        assert cover[y[te] == c].mean() >= 0.87


def test_dedup_groups_merges_duplicate_photos(tmp_path):
    from omni_oral.data import dedup_groups, leak_free_split
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        arr = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(tmp_path / f"p{i}.png")
        rows.append(dict(image=f"p{i}.png", patient_id=f"P{i}", label=i % 2))
    Image.open(tmp_path / "p0.png").save(tmp_path / "dup.jpg", quality=80)   # same photo, re-encoded, new id
    rows.append(dict(image="dup.jpg", patient_id="OTHER", label=0))
    g, audit = dedup_groups(rows, tmp_path)
    assert audit["duplicate_pairs"] == 1
    assert g[0]["patient_id"] == g[-1]["patient_id"]
    sp, _ = leak_free_split(rows, tmp_path)
    where = {r["image"]: k for k, v in sp.items() for r in v}
    assert where["p0.png"] == where["dup.jpg"]


def test_pdf_report_renders():
    from omni_oral.pdf_report import build_pdf
    buf = io.BytesIO(); Image.new("RGB", (224, 224), (200, 120, 120)).save(buf, "PNG")
    import base64
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    pdf = build_pdf(dict(probability=0.71, decision="refer", risk_band="High", recommendation="Refer.", conformal_set=["OPMD"],
                         uncertainty=0.05, ensemble_range=[0.6, 0.8], images=dict(input=url, gradcam=url, occlusion=url),
                         encoders=[dict(name="ConvNeXt-T", probability=0.7, heads=5)], image_only_probability=0.7,
                         metadata_probability=0.4, metadata_contributions=[dict(feature="Smoking · Yes", value=1, contribution=0.3)],
                         quality=dict(score=80, score_after=80, status="good", issues=[], fixes=[])),
                    dict(age=55, sex="Male"), "OO-TEST")
    assert pdf[:4] == b"%PDF" and len(pdf) > 3000
