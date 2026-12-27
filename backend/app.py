"""OMNI-Oral API.  Run:  .venv\\Scripts\\python -m uvicorn app:app --port 8010"""
from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from omni_oral import config as C

app = FastAPI(title="OMNI-Oral API", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_pipe = None


def pipe():
    global _pipe
    if _pipe is None:
        if not (C.ARTIFACTS_DIR / "fusion_head.pt").exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m omni_oral.train")
        from omni_oral.inference import Pipeline
        _pipe = Pipeline()
    return _pipe


@app.on_event("startup")
def _warm():
    try:
        pipe()
    except Exception as e:  # keep the API up so /health can report it
        print("[warn] model not loaded:", e)


@app.get("/api/health")
def health():
    return dict(status="ok", model_loaded=_pipe is not None, encoder=C.ENCODER_NAME,
                pretrained=getattr(_pipe, "pretrained", None), model_version=getattr(_pipe, "version", None),
                encoders=[m[0] for m in getattr(_pipe, "members", [])], tta=bool(getattr(_pipe, "tta", False)),
                artifacts=C.ARTIFACTS_DIR.name)


@app.get("/api/metrics")
def metrics():
    p = C.ARTIFACTS_DIR / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "metrics.json missing — train first")
    return json.loads(p.read_text())


@app.get("/api/samples")
def samples():
    p = C.ARTIFACTS_DIR / "samples" / "index.json"
    return json.loads(p.read_text()) if p.exists() else []


@app.get("/api/samples/{sid}.png")
def sample_img(sid: str):
    p = (C.ARTIFACTS_DIR / "samples" / f"{sid}.png").resolve()
    if p.parent != (C.ARTIFACTS_DIR / "samples").resolve() or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), age: str = Form(""), sex: str = Form(""),
                  smoking: str = Form("No"), alcohol: str = Form("No"), betel: str = Form("No"),
                  toluidine_blue: str = Form(""), salivary_biomarker: str = Form(""), explain: str = Form("1")):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read image")
    if age.strip():
        try:
            if not 1 <= float(age) <= 120:
                raise ValueError
        except ValueError:
            raise HTTPException(400, "age must be a number from 1 to 120, or left empty")
    from omni_oral.inference import UnusableImage
    try:
        return pipe().predict(img, age.strip() or None, sex, smoking, alcohol, betel, toluidine_blue or None, salivary_biomarker or None,
                             explain=explain not in ("0", "false", "no"))
    except UnusableImage as e:
        raise HTTPException(422, str(e))


@app.post("/api/report")
def report_pdf(body: dict = Body(...)):
    """PDF screening report rendered from a /api/predict result the client already holds."""
    from fastapi.responses import Response
    from omni_oral.pdf_report import build_pdf
    r = body.get("result")
    if not isinstance(r, dict) or "probability" not in r:
        raise HTTPException(400, "body must contain the prediction under 'result'")
    try:
        pdf = build_pdf(r, body.get("meta") or {}, body.get("case_id"), body.get("note"))
    except Exception as e:  # malformed images etc.
        raise HTTPException(400, f"could not render report: {e}")
    name = f"omni-oral-{body.get('case_id') or 'report'}.pdf".replace("/", "_")
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"'})


# Serve the built frontend (frontend/dist) if present, so one process runs everything.
import os
_dist = Path(os.environ.get("OMNI_UI_DIST") or Path(__file__).resolve().parent.parent / "frontend" / "dist")
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
