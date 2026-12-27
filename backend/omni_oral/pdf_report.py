"""One-page (two at most) PDF screening report for a single prediction, built with ReportLab.

The browser posts back the JSON it got from /api/predict (plus the risk profile it sent), so the
server keeps no patient data: the PDF is rendered from what the client already holds.
"""
from __future__ import annotations

import base64
import io
import time

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#0f1720")
MUTE = colors.HexColor("#5d6878")
TEAL = colors.HexColor("#0f9b8e")
CORAL = colors.HexColor("#e8553f")
AMBER = colors.HexColor("#d4900a")
LINE = colors.HexColor("#d9dee5")

VIEWS = [("input", "Input photo"), ("gradcam", "Grad-CAM (encoder ensemble)"), ("occlusion", "Occlusion sensitivity"),
         ("lesion", "Lesion focus"), ("attention", "Attention pooling")]


def _img(data_url: str | None, w: float):
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return RLImage(io.BytesIO(raw), width=w, height=w)


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_pdf(result: dict, meta: dict | None = None, case_id: str | None = None, note: str | None = None) -> bytes:
    meta = meta or {}
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title="OMNI-Oral screening report", author="OMNI-Oral research prototype")
    ss = getSampleStyleSheet()
    H = ParagraphStyle("h", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=18, textColor=INK, alignment=0, spaceAfter=2)
    S = ParagraphStyle("s", parent=ss["Normal"], fontName="Helvetica", fontSize=8.5, textColor=MUTE, leading=11)
    B = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, textColor=INK, leading=13)
    SEC = ParagraphStyle("sec", parent=B, fontName="Helvetica-Bold", fontSize=10, spaceBefore=8, spaceAfter=4)
    p = float(result.get("probability", 0))
    decision = result.get("decision") or ("refer" if p >= 0.5 else "routine")
    dcol = {"refer": CORAL, "indeterminate": AMBER, "routine": TEAL}.get(decision, INK)
    dtext = {"refer": "REFER for specialist examination", "indeterminate": "INDETERMINATE, refer", "routine": "ROUTINE review"}.get(decision, decision)

    el = [Paragraph("OMNI-Oral · oral lesion screening report", H),
          Paragraph(f"Generated {time.strftime('%Y-%m-%d %H:%M')} · case {_esc(case_id or '-')} · model v{result.get('model_version', 2)} · "
                    f"encoders: {_esc(', '.join(e['name'] for e in result.get('encoders') or []) or 'MobileNetV3-L')}", S),
          Spacer(1, 6)]

    big = ParagraphStyle("big", parent=B, fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=CORAL if p >= 0.5 else TEAL)
    cset = result.get("conformal_set")
    summary = [
        [Paragraph(f"{p * 100:.1f}%", big), Paragraph(f"<b>P(OPMD), calibrated</b><br/>{_esc(result.get('risk_band', ''))} risk band · "
                                                       f"ensemble range {result.get('ensemble_range', [p, p])[0] * 100:.0f}–{result.get('ensemble_range', [p, p])[1] * 100:.0f}% · "
                                                       f"spread ±{float(result.get('uncertainty') or 0) * 100:.1f} pts", B)],
        [Paragraph(f"<font color='#{dcol.hexval()[2:]}'><b>{dtext}</b></font>", B),
         Paragraph(_esc(result.get("recommendation", "")), B)],
    ]
    if cset is not None:
        summary.append([Paragraph("<b>90% conformal set</b>", B),
                        Paragraph(("{" + ", ".join(cset) + "}" if cset else "{ } (outside calibration range)") +
                                  (" · one class: the model is confident at the 90% level" if len(cset) == 1 else
                                   " · both classes plausible: not safe to rule out" if len(cset) == 2 else ""), B)])
    t = Table(summary, colWidths=[48 * mm, None])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                           ("LINEBELOW", (0, 0), (-1, -2), 0.4, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    el += [t]

    # images
    imgs = result.get("images") or {}
    cells, caps = [], []
    for k, label in VIEWS:
        im = _img(imgs.get(k), 40 * mm)
        if im is not None:
            cells.append(im); caps.append(Paragraph(label, S))
    if cells:
        el += [Paragraph("Visual evidence", SEC)]
        cells, caps = cells[:4], caps[:4]
        it = Table([cells, caps], colWidths=[44 * mm] * len(cells))
        it.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el += [it, Paragraph("Heat maps show where the model found evidence; they are explanations of the model, not lesion "
                             "delineations, and must not guide a biopsy site.", S)]

    # model breakdown
    rows = [["Component", "P(OPMD)"]]
    for e in result.get("encoders") or []:
        rows.append([f"Encoder · {e['name']} ({e.get('heads', 1)} heads, flip TTA)", f"{e['probability'] * 100:.1f}%"])
    rows += [["Image evidence with neutral metadata", f"{float(result.get('image_only_probability', 0)) * 100:.1f}%"],
             ["Metadata evidence · XGBoost DART", f"{float(result.get('metadata_probability', 0)) * 100:.1f}%"]]
    if result.get("attention_probability") is not None:
        rows.append(["Attention-pooling head (second opinion)", f"{float(result['attention_probability']) * 100:.1f}%"])
    rows.append(["Final calibrated ensemble", f"{p * 100:.1f}%"])
    el += [Paragraph("Model breakdown", SEC), _table(rows)]

    # risk profile + SHAP
    prof = [["Factor", "Value"]] + [[k.replace("_", " ").capitalize(), str(v or "unknown")] for k, v in meta.items() if k != "image"]
    shap = [["Risk-factor attribution (SHAP)", "Contribution"]] + [
        [c["feature"], f"{c['contribution']:+.2f}"] for c in sorted(result.get("metadata_contributions") or [], key=lambda c: -abs(c["contribution"]))[:6]]
    two = Table([[_table(prof), _table(shap)]], colWidths=[70 * mm, None])
    two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    el += [Paragraph("Patient risk profile", SEC), two]

    q = result.get("quality") or {}
    if q:
        el += [Paragraph("Image quality", SEC),
               Paragraph(f"Score {q.get('score')} / 100{' → ' + str(q.get('score_after')) if q.get('fixes') else ''} · status {q.get('status')}"
                         f"{' · issues: ' + _esc(', '.join(q.get('issues') or [])) if q.get('issues') else ''}"
                         f"{' · auto-corrected: ' + _esc(', '.join(q.get('fixes') or [])) if q.get('fixes') else ''}", B)]
    if note:
        el += [Paragraph("Clinician note", SEC), Paragraph(_esc(note), B)]
    el += [Spacer(1, 10), Paragraph("Research prototype trained on public datasets. Not a medical device, not a diagnosis, and not a "
                                    "substitute for clinical examination and biopsy. Decisions remain with the treating clinician.", S)]
    doc.build(el)
    return buf.getvalue()


def _table(rows):
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
                           ("TEXTCOLOR", (0, 0), (-1, -1), INK), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE), ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t
