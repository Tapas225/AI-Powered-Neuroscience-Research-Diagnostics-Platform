"""PDF version of the diagnostic report (ReportLab)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

_NAVY = colors.HexColor("#1f2d3d")
_GRID = colors.HexColor("#dde3ea")
_SHADE = colors.HexColor("#f4f6f8")


def _styles():
    ss = getSampleStyleSheet()
    base = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13, textColor=_NAVY)
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=17, alignment=0, textColor=_NAVY,
                                spaceAfter=2),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=_NAVY,
                             spaceBefore=10, spaceAfter=4),
        "body": base,
        "meta": ParagraphStyle("m", parent=base, fontSize=8.5, textColor=colors.HexColor("#5a6b7b")),
        "small": ParagraphStyle("s", parent=base, fontSize=8, leading=10.5),
        "box": ParagraphStyle("x", parent=base, backColor=_SHADE, borderPadding=6, spaceBefore=4,
                              spaceAfter=8),
    }


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, _GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TEXTCOLOR", (0, 0), (-1, -1), _NAVY),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), _SHADE))
    t.setStyle(TableStyle(st))
    return t


def _img(path: Path, width_mm: float) -> Optional[Image]:
    if not path or not Path(path).exists():
        return None
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    width = width_mm * mm
    return Image(str(path), width=width, height=width * h / w)


def build_pdf(path: Path, findings: Dict, session_id: str, patient_id: str, recording_id: str,
              figures: Dict[str, Path], disclaimer: str) -> Path:
    S = _styles()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"EEG report {patient_id}", author="NeuroDx (research prototype)")
    W = A4[0] - 32 * mm
    story = [
        _p("Automated EEG Seizure Detection Report", S["title"]),
        _p(f"Patient {patient_id} · Recording {recording_id} · Session {session_id} · "
           f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · Model {findings['model']}",
           S["meta"]),
        Spacer(1, 6),
        _p(f"Impression ({findings['confidence']} confidence)", S["h2"]),
        _p(findings["impression"], S["box"]),
    ]
    if "agreement" in findings:
        a = findings["agreement"]
        story.append(_p(f"Against annotations: {a['detected']}/{a['annotated']} detected, "
                        f"{a['false_alarms']} false alarm(s), onset latency {a['onset_latency_sec']} s.",
                        S["body"]))

    nar = findings.get("narrative")
    if nar:
        sec = nar["sections"]
        story.append(_p("Clinical narrative", S["h2"]))
        for key, label in [("clinical_summary", "Summary"), ("eeg_findings", "EEG findings"),
                           ("clinical_correlation", "Clinical correlation"),
                           ("literature_context", "Literature context")]:
            if sec.get(key):
                story.append(Paragraph(f"<b>{label}.</b> {escape(sec[key])}", S["body"]))
                story.append(Spacer(1, 3))
        if sec.get("considerations"):
            story.append(Paragraph("<b>Considerations for review.</b>", S["body"]))
            for c in sec["considerations"]:
                story.append(Paragraph(f"• {escape(c)}", S["body"]))
        if sec.get("limitations"):
            story.append(Paragraph(f"<b>Limitations.</b> {escape(sec['limitations'])}", S["body"]))
        story.append(_p(f"Written by: {nar['writer']}", S["meta"]))
        for w in nar.get("warnings", []):
            story.append(_p(f"Check: {w}", S["meta"]))

    rows = [["#", "Onset (s)", "Offset (s)", "Dur. (s)", "Peak P", "Mean P", "Most involved channels"]]
    for i, ev in enumerate(findings["events"], 1):
        rows.append([i, f"{ev['onset_sec']:.1f}", f"{ev['offset_sec']:.1f}", f"{ev['duration_sec']:.1f}",
                     f"{ev['peak_probability']:.2f}", f"{ev['mean_probability']:.2f}",
                     ", ".join(ev["top_channels"])])
    if len(rows) == 1:
        rows.append(["–", "", "", "", "", "", "No events above threshold"])
    story += [_p("Detected events", S["h2"]),
              _table(rows, [8 * mm, 20 * mm, 20 * mm, 18 * mm, 16 * mm, 16 * mm, W - 98 * mm])]

    notes = findings.get("clinical_notes")
    if notes:
        a = notes.get("attributes", {})
        nrows = [["Summary", Paragraph(escape(notes["summary"]), S["small"])]]
        for label, key in [("Symptoms", "symptoms"), ("History", "history"),
                           ("Current medications", "medications"), ("EEG / imaging terms", "eeg_findings"),
                           ("Negated / not current", "negated"), ("Uncertain", "uncertain"),
                           ("Family history", "family_history")]:
            nrows.append([label, Paragraph(escape(", ".join(notes[key]) or "–"), S["small"])])
        if "age" in a:
            nrows.insert(0, ["Patient", f"{a['age']} y, {a.get('sex', '')}"])
        story += [_p("Clinical notes", S["h2"]), _table(nrows, [38 * mm, W - 38 * mm], header=False)]

    pr = findings.get("prediction")
    if pr:
        story.append(_p("Seizure prediction (experimental)", S["h2"]))
        if pr["alarms"]:
            for a in pr["alarms"]:
                story.append(_p(f"Alarm at {a['time_sec']:.0f}s: seizure expected {a['window_start_sec']:.0f}–"
                                f"{a['window_end_sec']:.0f}s", S["body"]))
        else:
            story.append(_p("No pre-ictal alarm was raised.", S["body"]))
        story.append(_p(f"SPH {pr['config']['sph_sec']:.0f}s, SOP {pr['config']['sop_sec']:.0f}s. "
                        "Research only; prediction is far less reliable than detection.", S["meta"]))

    story.append(PageBreak())
    story.append(_p("Figures", S["h2"]))
    for key, title, width in [("overlay", "EEG with seizure-probability overlay", 178),
                              ("risk", "Seizure prediction: pre-ictal risk and alarms", 178),
                              ("timeline", "Seizure probability over time", 178),
                              ("topomap", "Scalp activity maps of detected events", 150),
                              ("heatmap", "Channel activity heatmap", 178),
                              ("eeg", "EEG excerpt at the most confident event", 178)]:
        im = _img(figures.get(key), width)
        if im:
            story.append(KeepTogether([_p(title, S["meta"]), im, Spacer(1, 6)]))

    lit = findings.get("literature")
    if lit and lit.get("status") == "ok":
        story.append(_p("Related literature", S["h2"]))
        for i, ev in enumerate(lit["evidence"], 1):
            story.append(Paragraph(f"<b>[{i}]</b> {escape(ev['citation'])} {escape(ev['id'])} "
                                   f"(relevance {ev['relevance']:.2f})", S["small"]))
            if ev.get("key_sentence"):
                story.append(Paragraph(f"<i>{escape(ev['key_sentence'])}</i>", S["small"]))
            story.append(Spacer(1, 3))

    if nar and any(nar["abstract"].values()):
        story.append(_p("Research abstract", S["h2"]))
        for k in ("background", "methods", "results", "conclusions"):
            if nar["abstract"].get(k):
                story.append(Paragraph(f"<b>{k.title()}:</b> {escape(nar['abstract'][k])}", S["body"]))

    mv = findings.get("model_validation") or {}
    strat = findings.get("analysis_strategy")
    if strat:
        a = strat["arm"]
        story_strat = [_p(f"Analysis strategy: model {a['model']}, threshold {a['threshold']:.2f}, "
                          f"smoothing {a['smoothing']} — {strat['reason']}.", S["body"])]
    else:
        story_strat = []
    story += [_p("Method & data quality", S["h2"]), *story_strat,
              _p(f"Windows analysed: {findings['windows_analysed']}; rejected for quality: "
                 f"{findings['windows_rejected_quality']}. Held-out validation: " +
                 (", ".join(f"{k}={v:.3f}" for k, v in mv.items()
                            if k in ("accuracy", "precision", "sensitivity", "specificity", "f1", "auroc"))
                  or "n/a") + ".", S["body"]),
              Spacer(1, 10), _p(disclaimer, S["meta"])]
    doc.build(story)
    return Path(path)
