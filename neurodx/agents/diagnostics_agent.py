"""Diagnostics Agent: turns analysis output into a clinician-readable report.

Produces, per session:
  report.html  self-contained (figures embedded), printable to PDF
  report.json  machine-readable findings
  *.png        probability timeline, channel heatmap, EEG at the top event
"""
from __future__ import annotations

import base64
import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis_agent import AnalysisResult  # noqa: E402
from .base import Agent  # noqa: E402
from .data_agent import Segments  # noqa: E402

DISCLAIMER = ("Research prototype. This report is generated automatically by a machine-learning "
              "model and is NOT a medical diagnosis. It has not been clinically validated and "
              "must be reviewed by a qualified clinician before any use.")


@dataclass
class DiagnosticReport:
    session_id: str
    patient_id: str
    findings: Dict
    html_path: Path
    json_path: Path
    figures: Dict[str, Path] = field(default_factory=dict)
    pdf_path: Optional[Path] = None
    interactive_path: Optional[Path] = None

    def to_dict(self) -> Dict:
        return {"session_id": self.session_id, "patient_id": self.patient_id,
                "findings": self.findings, "html_path": str(self.html_path),
                "json_path": str(self.json_path),
                "pdf_path": str(self.pdf_path) if self.pdf_path else None,
                "interactive_path": str(self.interactive_path) if self.interactive_path else None,
                "figures": {k: str(v) for k, v in self.figures.items()}}


def _confidence_label(p: float) -> str:
    if p >= 0.9:
        return "high"
    if p >= 0.7:
        return "moderate"
    if p >= 0.5:
        return "low"
    return "none"


class DiagnosticsAgent(Agent):
    name = "diagnostics_agent"

    def __init__(self, report_dir: Path, pdf: bool = True, interactive: bool = True):
        super().__init__()
        self.report_dir = Path(report_dir)
        self.pdf, self.interactive = pdf, interactive

    # ---- figures ---------------------------------------------------------
    @staticmethod
    def _shade(ax, spans: Sequence[Tuple[float, float]], color, label):
        for k, (a, b) in enumerate(spans):
            ax.axvspan(a, b, color=color, alpha=0.25, label=label if k == 0 else None, lw=0)

    def fig_timeline(self, res: AnalysisResult, truth) -> plt.Figure:
        t = res.starts + res.window_sec / 2
        fig, ax = plt.subplots(figsize=(11, 2.8))
        ax.plot(t, res.raw_proba, color="#9aa5b1", lw=0.8, label="window probability")
        ax.plot(t, res.proba, color="#1f4e79", lw=1.6, label="smoothed")
        ax.axhline(res.threshold, color="#c0392b", ls="--", lw=1, label="threshold")
        self._shade(ax, [(e.onset_sec, e.offset_sec) for e in res.events], "#e67e22", "detected")
        if truth:
            for k, (a, b) in enumerate(truth):
                ax.hlines(1.04, a, b, color="#27ae60", lw=5,
                          label="annotated seizure" if k == 0 else None)
        ax.set_ylim(-0.02, 1.1)
        ax.set_xlim(0, t[-1] + res.window_sec / 2 if len(t) else 1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("P(seizure)")
        ax.legend(loc="upper left", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0, 1.25))
        fig.tight_layout()
        return fig

    def fig_risk(self, res: AnalysisResult, pred: Dict, truth) -> plt.Figure:
        cfg = pred["config"]
        t = res.starts + res.window_sec
        fig, ax = plt.subplots(figsize=(11, 2.6))
        ax.plot(t, pred["risk"], color="#7d3c98", lw=1.5, label="pre-ictal risk (causal)")
        ax.axhline(cfg["threshold"], color="#c0392b", ls="--", lw=1, label="alarm threshold")
        for k, a in enumerate(pred["alarms"]):
            ax.axvline(a["time_sec"], color="#c0392b", lw=1.2)
            ax.axvspan(a["window_start_sec"], a["window_end_sec"], color="#f5b7b1", alpha=0.35, lw=0,
                       label="predicted onset window" if k == 0 else None)
        for k, (on, off) in enumerate(truth or []):
            ax.axvspan(on, off, color="#27ae60", alpha=0.35, lw=0, label="annotated seizure" if k == 0 else None)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, t[-1] if len(t) else 1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("risk")
        ax.legend(loc="upper left", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0, 1.3))
        fig.tight_layout()
        return fig

    def fig_heatmap(self, res: AnalysisResult) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(11, 4.2))
        end = res.starts[-1] + res.window_sec if len(res.starts) else 1
        im = ax.imshow(res.activity, aspect="auto", cmap="magma", vmin=0, vmax=10,
                       extent=[0, end, len(res.ch_names) - 0.5, -0.5], interpolation="nearest")
        ax.set_yticks(range(len(res.ch_names)))
        ax.set_yticklabels(res.ch_names, fontsize=7)
        for e in res.events:
            ax.axvline(e.onset_sec, color="cyan", lw=1)
            ax.axvline(e.offset_sec, color="cyan", lw=1, ls=":")
        ax.set_xlabel("time (s)")
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.set_label("line-length activity (robust z)")
        fig.tight_layout()
        return fig

    def fig_eeg(self, seg: Segments, res: AnalysisResult, span_sec: float = 20.0) -> Optional[plt.Figure]:
        if seg.signal is None:
            return None
        if res.events:
            ev = max(res.events, key=lambda e: e.peak_probability)
            center = ev.onset_sec
        else:
            center = float(res.starts[int(np.argmax(res.proba))] if len(res.proba) else 0)
        sf = seg.sfreq
        a = int(max(0, (center - span_sec / 2)) * sf)
        b = min(seg.signal.shape[1], a + int(span_sec * sf))
        x = seg.signal[:, a:b]
        t = np.arange(a, b) / sf
        fig, ax = plt.subplots(figsize=(11, 5.5))
        offset = 8.0
        for i, ch in enumerate(seg.ch_names):
            ax.plot(t, x[i] - i * offset, lw=0.5, color="#1f2d3d")
        ax.set_yticks([-i * offset for i in range(len(seg.ch_names))])
        ax.set_yticklabels(seg.ch_names, fontsize=7)
        if res.events:
            ax.axvline(center, color="#c0392b", lw=1, label="detected onset")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("time (s)")
        ax.set_xlim(t[0], t[-1])
        ax.set_title("Preprocessed EEG (0.5–40 Hz, robust z) around the most confident event",
                     fontsize=9)
        fig.tight_layout()
        return fig

    # ---- report ----------------------------------------------------------
    @staticmethod
    def impression(s: Dict) -> str:
        """One-line EEG impression from an AnalysisResult.summary() dict."""
        conf = _confidence_label(s["seizure_probability"])
        if s["seizure_detected"]:
            ev = s["events"]
            return (f"{len(ev)} seizure-like event(s) detected "
                    f"({conf} confidence, peak P={s['seizure_probability']:.2f}). "
                    f"First onset at {ev[0]['onset_sec']:.0f}s; most involved channels: "
                    f"{', '.join(ev[0]['top_channels'])}.")
        return ("No seizure-like activity detected above threshold "
                f"(max P={s['seizure_probability']:.2f}).")

    def build_findings(self, res: AnalysisResult, seg: Segments, truth, notes=None,
                       knowledge=None) -> Dict:
        s = res.summary()
        conf = _confidence_label(s["seizure_probability"])
        f = {**s, "confidence": conf, "impression": self.impression(s),
             "recording_duration_sec": round(float(res.starts[-1] + res.window_sec), 1)
             if len(res.starts) else 0.0,
             "missing_channels": seg.missing_channels,
             "model_validation": res.model_metrics.get("test", {})}
        if notes is not None:
            f["clinical_notes"] = notes.to_dict()
        if knowledge is not None:
            f["literature"] = knowledge.to_dict()
        if truth is not None:
            f["annotated_seizures"] = [{"onset_sec": a, "offset_sec": b} for a, b in truth]
            f["agreement"] = self._agreement(res, truth)
        return f

    @staticmethod
    def _agreement(res: AnalysisResult, truth) -> Dict:
        def overlaps(a, b):
            return min(a[1], b[1]) > max(a[0], b[0])
        det = [(e.onset_sec, e.offset_sec) for e in res.events]
        hit = sum(any(overlaps(t, d) for d in det) for t in truth)
        fp = sum(not any(overlaps(d, t) for t in truth) for d in det)
        latency = []
        for t in truth:
            m = [d for d in det if overlaps(t, d)]
            if m:
                latency.append(round(min(d[0] for d in m) - t[0], 1))
        return {"annotated": len(truth), "detected": hit, "false_alarms": fp,
                "onset_latency_sec": latency}

    @staticmethod
    def _png_b64(path: Path) -> str:
        return base64.b64encode(path.read_bytes()).decode()

    @staticmethod
    def _notes_html(n: Optional[Dict]) -> str:
        if not n:
            return ""
        e = html.escape

        def chips(vals, cls=""):
            return " ".join(f"<span class='chip {cls}'>{e(v)}</span>" for v in vals) or "<i>none</i>"
        a = n.get("attributes", {})
        demo = ", ".join(str(x) for x in (f"{a['age']} y" if "age" in a else None, a.get("sex")) if x)
        freq = "; ".join(x["text"] for x in a.get("seizure_frequency", []))
        rows = [("Symptoms", chips(n["symptoms"])), ("History", chips(n["history"])),
                ("Current medications", chips(n["medications"])),
                ("Prior EEG / imaging terms", chips(n["eeg_findings"])),
                ("Negated / not current", chips(n["negated"], "neg")),
                ("Uncertain", chips(n["uncertain"], "unc")),
                ("Family history", chips(n["family_history"]))]
        if demo:
            rows.insert(0, ("Patient", e(demo)))
        if freq:
            rows.append(("Reported frequency", e(freq)))
        body = "".join(f"<tr><th style='width:190px'>{k}</th><td>{v}</td></tr>" for k, v in rows)
        warn = "".join(f"<p class=warn>{e(w)}</p>" for w in n.get("warnings", []))
        return (f"<h2>Clinical notes</h2><p><b>Summary:</b> {e(n['summary'])}</p>"
                f"<table>{body}</table><p class=meta>Extraction backend: {e(n['backend'])}</p>{warn}")

    @staticmethod
    def _literature_html(k: Optional[Dict]) -> str:
        if not k:
            return ""
        e = html.escape
        head = "<h2>Related literature</h2>"
        if k["status"] != "ok":
            msg = {"unavailable": "Literature search unavailable (no network access to the sources).",
                   "no_results": "No matching publications found.",
                   "skipped": "Literature search disabled."}.get(k["status"], k["status"])
            q = "; ".join(k["queries"])
            return f"{head}<p class=warn>{e(msg)}</p><p class=meta>Queries: {e(q)}</p>"
        items = []
        for i, ev in enumerate(k["evidence"], 1):
            link = f"<a href='{e(ev['url'])}' target=_blank>{e(ev['id'])}</a>" if ev.get("url") else e(ev["id"])
            matched = (" · matches: " + ", ".join(e(m) for m in ev["matched_concepts"])) if ev["matched_concepts"] else ""
            items.append(f"<li id='ref{i}'><b>[{i}]</b> {e(ev['citation'])} {link}<br>"
                         f"<span class=meta>relevance {ev['relevance']:.2f}{matched}</span>"
                         + (f"<blockquote>{e(ev['key_sentence'])}</blockquote>" if ev["key_sentence"] else "")
                         + "</li>")
        idx = {ev["id"]: i for i, ev in enumerate(k["evidence"], 1)}
        links = "".join(f"<li>{e(l['finding'])} → " + ", ".join(f"[{idx[p]}]" for p in l["papers"]) + "</li>"
                        for l in k["links"])
        links_html = f"<h3>Evidence links</h3><ul>{links}</ul>" if links else ""
        return (f"{head}<p class=meta>Retrieved via {e(', '.join(k['queries']))} · ranked by "
                f"{e(k['embedder'])} similarity to this patient's context. Retrieval results for "
                f"review, not conclusions.</p><ol class=refs>{''.join(items)}</ol>{links_html}")

    @staticmethod
    def _cite_links(text: str, refs: List[Dict]) -> str:
        """Escape text, then turn [n] into links to the matching paper."""
        out = html.escape(text)
        urls = {r["n"]: r for r in refs}

        def link(m):
            parts = []
            for n in re.findall(r"\d+", m.group(1)):
                r = urls.get(int(n))
                parts.append(f"<a href='#ref{n}' title='{html.escape(r['citation'])}'>{n}</a>" if r else n)
            return "[" + ", ".join(parts) + "]"
        return re.sub(r"\[(\d+(?:,\s*\d+)*)\]", link, out)

    def _narrative_html(self, nar: Optional[Dict]) -> str:
        if not nar:
            return ""
        e, sec, refs = html.escape, nar["sections"], nar.get("references", [])
        parts = []
        for key, label in [("clinical_summary", "Summary"), ("eeg_findings", "EEG findings"),
                           ("clinical_correlation", "Clinical correlation"),
                           ("literature_context", "Literature context")]:
            if sec.get(key):
                parts.append(f"<p><b>{label}.</b> {self._cite_links(sec[key], refs)}</p>")
        if sec.get("considerations"):
            parts.append("<p><b>Considerations for review.</b></p><ul>" + "".join(
                f"<li>{self._cite_links(c, refs)}</li>" for c in sec["considerations"]) + "</ul>")
        if sec.get("limitations"):
            parts.append(f"<p><b>Limitations.</b> {e(sec['limitations'])}</p>")
        warn = "".join(f"<li>{e(w)}</li>" for w in nar.get("warnings", []))
        warn = f"<ul class=warn>{warn}</ul>" if warn else ""
        return (f"<h2>Clinical narrative</h2><div class=narrative>{''.join(parts)}</div>"
                f"<p class=meta>Written by <b>{e(nar['writer'])}</b> from the structured findings "
                f"below; automatically checked for citation validity and unsupported numbers.</p>{warn}")

    @staticmethod
    def _prediction_html(p: Optional[Dict]) -> str:
        if not p:
            return ""
        e, c = html.escape, p["config"]
        if p["alarms"]:
            rows = "".join(f"<li>Alarm at {a['time_sec']:.0f}s → seizure expected between "
                           f"{a['window_start_sec']:.0f}s and {a['window_end_sec']:.0f}s</li>" for a in p["alarms"])
            body = f"<ul>{rows}</ul>"
        else:
            body = "<p>No pre-ictal alarm was raised.</p>"
        ev = p.get("evaluation")
        evtxt = (f"<p><b>Against annotations:</b> {ev['predicted']}/{ev['seizures']} seizures preceded by a "
                 f"correct alarm, {ev['false_alarms']} false alarm(s).</p>") if ev else ""
        return (f"<h2>Seizure prediction <span class=meta>(experimental)</span></h2>{body}{evtxt}"
                f"<p class=meta>Model {e(p['model'])}; horizon (SPH) {c['sph_sec']:.0f}s, occurrence period "
                f"(SOP) {c['sop_sec']:.0f}s, max risk {p['max_risk']:.2f}. Prediction is much less reliable than "
                f"detection and is shown for research only.</p>")

    @staticmethod
    def _strategy_html(p: Optional[Dict]) -> str:
        if not p:
            return ""
        a, e = p["arm"], html.escape
        return (f"<p><b>Analysis strategy:</b> model {e(a['model'])}, threshold {a['threshold']:.2f}, "
                f"smoothing {a['smoothing']} window(s) — {e(p['reason'])} "
                f"(expected feedback score {p['expected_reward']:.2f}"
                + ("" if p["is_default"] else f" vs {p['default_expected_reward']:.2f} for defaults")
                + ").</p>")

    @staticmethod
    def _abstract_html(nar: Optional[Dict]) -> str:
        if not nar or not any(nar["abstract"].values()):
            return ""
        e = html.escape
        body = "".join(f"<p><b>{k.title()}:</b> {e(v)}</p>" for k, v in nar["abstract"].items() if v)
        return f"<h2>Research abstract</h2><div class=abstract>{body}</div>"

    def render_html(self, f: Dict, session_id: str, patient_id: str, recording_id: str,
                    figures: Dict[str, Path]) -> str:
        e = html.escape
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{ev['onset_sec']:.1f}</td><td>{ev['offset_sec']:.1f}</td>"
            f"<td>{ev['duration_sec']:.1f}</td><td>{ev['peak_probability']:.2f}</td>"
            f"<td>{ev['mean_probability']:.2f}</td><td>{e(', '.join(ev['top_channels']))}</td></tr>"
            for i, ev in enumerate(f["events"])
        ) or "<tr><td colspan=7>No events above threshold</td></tr>"
        mv = f.get("model_validation") or {}
        mv_txt = (", ".join(f"{k}={v:.3f}" for k, v in mv.items()
                            if k in ("accuracy", "precision", "sensitivity", "specificity", "f1", "auroc")) or "n/a")
        agreement = ""
        if "agreement" in f:
            a = f["agreement"]
            agreement = (f"<p><b>Against annotations:</b> {a['detected']}/{a['annotated']} "
                         f"annotated seizures detected, {a['false_alarms']} false alarm(s), "
                         f"onset latency {a['onset_latency_sec']} s.</p>")
        badge = {"high": "#c0392b", "moderate": "#e67e22", "low": "#f1c40f", "none": "#27ae60"}[
            f["confidence"]]
        figs = "".join(
            f"<h3>{e(title)}</h3><img alt='{key}' src='data:image/png;base64,{self._png_b64(figures[key])}'/>"
            for key, title in [("overlay", "EEG with seizure-probability overlay"),
                               ("risk", "Seizure prediction: pre-ictal risk and alarms"),
                               ("timeline", "Seizure probability over time"),
                               ("topomap", "Scalp activity maps of detected events"),
                               ("heatmap", "Channel activity heatmap"),
                               ("eeg", "EEG excerpt")] if key in figures
        )
        links = []
        if f.get("_interactive"):
            links.append("<a href='interactive.html'>interactive timeline</a>")
        if f.get("_pdf"):
            links.append("<a href='report.pdf'>PDF</a>")
        links_html = f"<p class=meta>Also: {' · '.join(links)}</p>" if links else ""
        missing = (f"<p class=warn>Missing channels (zero-filled): "
                   f"{e(', '.join(f['missing_channels']))}</p>" if f["missing_channels"] else "")
        return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>EEG Seizure Report – {e(patient_id)}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:960px;margin:24px auto;
color:#1f2d3d;padding:0 16px}} h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:17px;border-bottom:1px solid #dde;padding-bottom:4px;margin-top:28px}}
h3{{font-size:14px;margin:18px 0 6px}} table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border:1px solid #dde;padding:5px 8px;text-align:left}} th{{background:#f4f6f8}}
img{{width:100%}} .meta{{color:#5a6b7b;font-size:13px}} .badge{{display:inline-block;padding:2px 10px;border-radius:10px;color:#fff;background:{badge};font-size:12px}}
.impression{{background:#f4f6f8;padding:12px 14px;border-left:4px solid {badge}}} .warn{{color:#b9770e}}
.chip{{display:inline-block;background:#e8f0f8;border-radius:10px;padding:1px 9px;margin:2px;font-size:12px}}
.chip.neg{{background:#f2f2f2;color:#7b8a99;text-decoration:line-through}} .chip.unc{{background:#fdf2d9}}
ol.refs{{list-style:none;padding-left:0;font-size:13px}} ul{{font-size:13px}} ol.refs li{{margin-bottom:12px}}
blockquote{{margin:4px 0 0 14px;color:#41505e;font-style:italic;border-left:3px solid #dde;padding-left:8px}}
.narrative p{{margin:6px 0;line-height:1.5}} .abstract{{font-size:14px;line-height:1.5}}
img[alt=topomap]{{max-width:620px}} @media print{{body{{max-width:none}} h2{{break-after:avoid}} img{{break-inside:avoid}}}}
.disclaimer{{font-size:11.5px;color:#7b8a99;border-top:1px solid #dde;margin-top:30px;padding-top:10px}}
</style></head><body>
<h1>Automated EEG Seizure Detection Report</h1>
<div class=meta>Patient <b>{e(patient_id)}</b> · Recording {e(recording_id)} · Session {e(session_id)}<br>
Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Model <b>{e(f['model'])}</b>
· Duration {f['recording_duration_sec']:.0f}s</div>
<h2>Impression <span class=badge>{e(f['confidence'])} confidence</span></h2>
<div class=impression>{e(f['impression'])}</div>
{agreement}
{self._narrative_html(f.get("narrative"))}
{self._notes_html(f.get("clinical_notes"))}
<h2>Detected events</h2>
<table><tr><th>#</th><th>Onset (s)</th><th>Offset (s)</th><th>Duration (s)</th><th>Peak P</th><th>Mean P</th><th>Most involved channels</th></tr>{rows}</table>
{self._prediction_html(f.get("prediction"))}
<h2>Figures</h2>{links_html}{figs}
{self._literature_html(f.get("literature"))}
{self._abstract_html(f.get("narrative"))}
<h2>Method & data quality</h2>
<p>Pipeline: montage alignment → 0.5–40 Hz band-pass + line-noise notch → robust per-channel
normalisation → {f.get('windows_analysed', 0)} overlapping windows → <b>{e(f['model'])}</b> classifier →
temporal smoothing → event detection (threshold {f['threshold']}).</p>
{self._strategy_html(f.get("analysis_strategy"))}
<p>Windows rejected for signal quality: {f['windows_rejected_quality']}.
Held-out model validation: {e(mv_txt)}.</p>{missing}
<p class=disclaimer>{e(DISCLAIMER)}</p>
</body></html>"""

    def run(self, res: AnalysisResult, seg: Segments, session_id: str, patient_id: str,
            truth: Optional[List[Tuple[float, float]]] = None, notes=None,
            knowledge=None, narrative=None, policy=None, prediction=None) -> DiagnosticReport:
        from .. import viz

        out = self.report_dir / session_id
        out.mkdir(parents=True, exist_ok=True)
        figures: Dict[str, Path] = {}
        makers = [
            ("overlay", lambda: viz.eeg_probability_overlay(seg.signal, seg.sfreq, seg.ch_names,
                                                            res.starts, res.window_sec, res.proba)
             if seg.signal is not None and len(res.proba) else None),
            ("timeline", lambda: self.fig_timeline(res, truth)),
            ("topomap", lambda: viz.event_topomaps(res.activity, res.starts, res.window_sec,
                                                   res.ch_names, res.events)),
            ("heatmap", lambda: self.fig_heatmap(res)),
            ("eeg", lambda: self.fig_eeg(seg, res)),
            ("risk", lambda: self.fig_risk(res, prediction, truth) if prediction else None),
        ]
        for key, make in makers:
            try:
                fig = make()
            except Exception as exc:  # a broken figure must not lose the whole report
                self.log.warning("figure %s failed: %s", key, exc)
                continue
            if fig is None:
                continue
            path = out / f"{key}.png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            figures[key] = path
        findings = self.build_findings(res, seg, truth, notes, knowledge)
        if narrative is not None:
            findings["narrative"] = narrative.to_dict()
        if policy is not None:
            findings["analysis_strategy"] = policy
        if prediction is not None:
            findings["prediction"] = {k: v for k, v in prediction.items() if k != "risk"}
        interactive_path = None
        if self.interactive and len(res.proba):
            interactive_path = viz.interactive_timeline(
                out / "interactive.html", res.starts, res.window_sec, res.proba, res.raw_proba,
                res.activity, res.ch_names, res.threshold, res.events,
                f"{patient_id} · {seg.recording_id} · session {session_id}")
        pdf_path = None
        if self.pdf:
            try:
                from ..pdf import build_pdf
                pdf_path = build_pdf(out / "report.pdf", findings, session_id, patient_id,
                                     seg.recording_id, figures, DISCLAIMER)
            except Exception as exc:
                self.log.warning("PDF export failed: %s", exc)
        findings["_interactive"], findings["_pdf"] = bool(interactive_path), bool(pdf_path)
        html_path = out / "report.html"
        html_path.write_text(self.render_html(findings, session_id, patient_id,
                                              seg.recording_id, figures), encoding="utf-8")
        findings.pop("_interactive"), findings.pop("_pdf")
        json_path = out / "report.json"
        json_path.write_text(json.dumps({"session_id": session_id, "patient_id": patient_id,
                                         "recording_id": seg.recording_id, "findings": findings,
                                         "disclaimer": DISCLAIMER}, indent=2, default=float))
        return DiagnosticReport(session_id, patient_id, findings, html_path, json_path, figures,
                                pdf_path, interactive_path)
