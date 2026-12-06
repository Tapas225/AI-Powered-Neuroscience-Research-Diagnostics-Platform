"""FastAPI service: upload EEG -> orchestrated analysis -> report.

Run:  uvicorn neurodx.api.app:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..agents.orchestrator import Orchestrator
from ..config import get_settings
from ..models import MODELS
from .security import AuditLog, AuthError, Identity, RateLimiter, authenticate

app = FastAPI(title="NeuroDx – EEG Seizure Detection API", version=__version__,
              description="EEG seizure detection, clinical-note NLP, literature RAG, generative reports, feedback-driven adaptation, MLOps. Research prototype, not a medical device.")

log = logging.getLogger("neurodx.api")
_ORCH: Optional[Orchestrator] = None

# --- production settings (env) ----------------------------------------------
# NEURODX_API_KEY: if set, every request except the public paths needs header X-API-Key.
# NEURODX_CORS_ORIGINS: comma-separated origins allowed to call the API from a browser.
PUBLIC_PATHS = ("/health", "/ready", "/docs", "/openapi.json", "/app")
_cors = [o.strip() for o in os.environ.get("NEURODX_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:
    app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["GET", "POST"],
                       allow_headers=["X-API-Key", "Content-Type"])


_limiter = RateLimiter(os.environ.get("NEURODX_RATE_LIMIT", ""))   # e.g. "30/minute" (POST only)
_AUDIT: Optional[AuditLog] = None


def audit() -> AuditLog:
    global _AUDIT
    if _AUDIT is None:
        _AUDIT = AuditLog(Path(os.environ.get("NEURODX_AUDIT_PATH", "artifacts/audit.jsonl")))
    return _AUDIT


def set_audit(a: Optional[AuditLog]) -> None:
    global _AUDIT
    _AUDIT = a


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "")


@app.middleware("http")
async def auth_and_access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    path = request.url.path
    is_public = path == "/" or any(path == p or path.startswith(p + "/") for p in PUBLIC_PATHS)
    if request.method == "OPTIONS" or is_public:
        request.state.identity = Identity("public", role="viewer")
    else:
        try:
            request.state.identity = authenticate({k.lower(): v for k, v in request.headers.items()})
        except AuthError as exc:
            log.info("request", extra={"request_id": rid, "path": path, "status": exc.status})
            return JSONResponse({"detail": exc.detail}, status_code=exc.status,
                                headers={"X-Request-ID": rid})
        if request.method == "POST":
            wait = _limiter.allow(request.state.identity.subject)
            if wait is not None:
                return JSONResponse({"detail": f"rate limit exceeded; retry in {wait}s"},
                                    status_code=429, headers={"Retry-After": str(int(wait) + 1),
                                                              "X-Request-ID": rid})
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    log.info("request", extra={"request_id": rid, "method": request.method, "path": path,
                               "status": response.status_code,
                               "ms": round((time.perf_counter() - t0) * 1000, 1)})
    return response
_PATIENT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
ALLOWED = {".edf", ".npz"}
MAX_UPLOAD_MB = 512


def require(role: str):
    """Dependency: the caller must hold at least `role` (viewer < clinician < admin)."""
    def dep(request: Request) -> Identity:
        ident: Identity = getattr(request.state, "identity", Identity("anonymous"))
        if not ident.can(role):
            audit().record(ident, "denied", request.url.path, outcome="forbidden",
                           request_id=request.state.request_id, ip=_client_ip(request))
            raise HTTPException(403, f"requires role '{role}' (you are '{ident.role}')")
        return ident
    return dep


def _audit(request: Request, ident: Identity, action: str, resource: str = "", **kw):
    audit().record(ident, action, resource, request_id=getattr(request.state, "request_id", ""),
                   ip=_client_ip(request), **kw)


def get_orchestrator() -> Orchestrator:
    global _ORCH
    if _ORCH is None:
        try:
            _ORCH = Orchestrator(get_settings())
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc
    return _ORCH


def set_orchestrator(orch: Optional[Orchestrator]) -> None:
    """Inject a pre-built orchestrator (tests, custom deployments)."""
    global _ORCH
    _ORCH = orch


def _serve(session: Dict, local: Optional[str], s3_name: str, media_type: str, filename: str = None):
    """Local file if this host has it, otherwise a presigned S3 link (stateless hosts)."""
    if local and Path(local).exists():
        return FileResponse(local, media_type=media_type, filename=filename)
    uri = ((session.get("s3") or {}).get("reports") or {}).get(s3_name)
    url = get_orchestrator().store.presign(uri) if uri else None
    if url:
        return RedirectResponse(url, status_code=307)
    raise HTTPException(404, "artifact not available on this host")


def _session_or_404(session_id: str):
    s = get_orchestrator().memory.get(session_id)
    if not s:
        raise HTTPException(404, "session not found")
    return s


@app.get("/ready")
def ready():
    """Readiness: the model loads and memory is reachable (for load balancers)."""
    try:
        orch = get_orchestrator()
        orch.memory.get("readiness-probe")
    except HTTPException as exc:
        return JSONResponse({"ready": False, "reason": exc.detail}, status_code=503)
    except Exception as exc:
        return JSONResponse({"ready": False, "reason": f"{type(exc).__name__}: {exc}"}, status_code=503)
    return {"ready": True, "model": orch.model.name,
            "model_version": (orch.model.metrics or {}).get("version"),
            "adaptive": orch.policy is not None}


@app.get("/health")
def health():
    s = get_settings()
    trained = sorted(p.name for p in s.model_dir.glob("*") if (p / "meta.json").exists()) \
        if s.model_dir.exists() else []
    return {"status": "ok", "version": __version__, "active_model": s.model_name,
            "storage": "s3" if s.s3_bucket else "local",
            "trained_models": trained, "available_architectures": sorted(MODELS)}


def _run_upload(file: UploadFile, patient_id: str, notes: str = "", literature: bool = True,
                narrative: bool = True):
    if not _PATIENT_RE.match(patient_id):
        raise HTTPException(422, "patient_id must be 1-64 chars of letters, digits, '_' or '-'")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Upload .edf or .npz")
    if len(notes) > 100_000:
        raise HTTPException(413, "notes longer than 100k characters")
    orch = get_orchestrator()
    with tempfile.TemporaryDirectory() as tmp:
        stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(file.filename).stem)[:80] or "upload"
        path = Path(tmp) / f"{stem}{suffix}"
        with path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        if path.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
        try:
            session = orch.run(path, patient_id=patient_id, notes=notes or None,
                               literature=literature, narrative=narrative)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    sid = session["session_id"]
    return {**session, "report_url": f"/sessions/{sid}/report",
            "pdf_url": f"/sessions/{sid}/report.pdf" if session.get("report_pdf") else None,
            "interactive_url": f"/sessions/{sid}/interactive" if session.get("interactive_html") else None}


@app.post("/analyze")
def analyze(file: UploadFile = File(..., description="EEG recording (.edf or .npz)"),
            patient_id: str = Form("anonymous"),
            notes: str = Form("", description="Free-text clinical notes (optional)"),
            literature: bool = Form(True, description="Search PubMed/arXiv for related studies"),
            narrative: bool = Form(True, description="Write the narrative report (LLM or template)"),
            request: Request = None, ident: Identity = Depends(require("clinician"))):
    r = _run_upload(file, patient_id, notes, literature, narrative)
    _audit(request, ident, "analyze", f"session:{r['session_id']}", patient_id=patient_id,
           has_notes=bool(notes))
    return r


@app.post("/api/v1/analyze-eeg")
def analyze_eeg_v1(patient_id: str, file: UploadFile = File(...), request: Request = None,
                   ident: Identity = Depends(require("clinician"))):
    """Endpoint from specs.md: EEG file + patient_id -> session_id and report link."""
    r = _run_upload(file, patient_id, literature=False)
    _audit(request, ident, "analyze", f"session:{r['session_id']}", patient_id=patient_id)
    return {"session_id": r["session_id"], "status": r["status"],
            "report_path": r.get("report_pdf") or r["report_html"],
            "report_url": r["report_url"], "pdf_url": r["pdf_url"],
            "seizure_detected": r["findings"]["seizure_detected"],
            "seizure_probability": r["findings"]["seizure_probability"]}


@app.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request, ident: Identity = Depends(require("viewer"))):
    s = _session_or_404(session_id)
    _audit(request, ident, "view_session", f"session:{session_id}", patient_id=s.get("patient_id"))
    return s


@app.get("/sessions/{session_id}/report", response_class=HTMLResponse)
def get_report(session_id: str, request: Request, ident: Identity = Depends(require("viewer"))):
    s = _session_or_404(session_id)
    _audit(request, ident, "view_report", f"session:{session_id}", patient_id=s.get("patient_id"))
    if s.get("status") != "completed":
        raise HTTPException(409, f"session status is {s.get('status')}")
    return _serve(s, s.get("report_html"), "report.html", "text/html")


@app.get("/sessions/{session_id}/report.pdf")
def get_report_pdf(session_id: str, request: Request, ident: Identity = Depends(require("viewer"))):
    s = _session_or_404(session_id)
    _audit(request, ident, "download_pdf", f"session:{session_id}", patient_id=s.get("patient_id"))
    if not s.get("report_pdf"):
        raise HTTPException(404, "no PDF for this session")
    return _serve(s, s["report_pdf"], "report.pdf", "application/pdf",
                  f"{s['patient_id']}_{session_id}_report.pdf")


@app.get("/sessions/{session_id}/interactive", response_class=HTMLResponse)
def get_interactive(session_id: str, ident: Identity = Depends(require("viewer"))):
    s = _session_or_404(session_id)
    if not s.get("interactive_html"):
        raise HTTPException(404, "no interactive view for this session")
    return _serve(s, s["interactive_html"], "interactive.html", "text/html")


@app.get("/sessions/{session_id}/eeg")
def get_eeg(session_id: str, request: Request, start: float = 0.0, duration: float = 20.0,
            max_points: int = 2000, ident: Identity = Depends(require("viewer"))):
    """A time window of the preprocessed EEG for the browser viewer (downsampled by
    mean-pooling; the signal is already low-passed at 40 Hz)."""
    import numpy as np

    s = _session_or_404(session_id)
    path = s.get("signal_path")
    if not path or not Path(path).exists():
        uri = ((s.get("s3") or {}).get("reports") or {}).get("signal.npz")
        if not uri:
            raise HTTPException(404, "no EEG stored for this session")
        path = get_orchestrator().store.get_file(uri, Path(tempfile.gettempdir()) / f"{session_id}_signal.npz")
    z = np.load(path)
    sig, sf = z["signal"], float(z["sfreq"])
    total = sig.shape[1] / sf
    duration = float(min(max(duration, 1.0), 120.0))
    start = float(min(max(start, 0.0), max(total - duration, 0.0)))
    a, b = int(start * sf), int(min(total, start + duration) * sf)
    k = max(1, int(np.ceil((b - a) / max(100, min(max_points, 10000)))))
    seg = sig[:, a:b].astype(np.float32)
    n = (seg.shape[1] // k) * k
    seg = seg[:, :n].reshape(seg.shape[0], -1, k).mean(axis=2)
    starts, win = z["starts"], float(z["window_sec"])
    m = (starts + win >= start) & (starts <= start + duration)
    _audit(request, ident, "view_eeg", f"session:{session_id}", patient_id=s.get("patient_id"),
           start=round(start, 1), duration=duration)
    return {"start": start, "duration": duration, "total_duration": total, "sfreq": sf / k,
            "channels": [str(c) for c in z["ch_names"]], "data": np.round(seg, 2).tolist(),
            "proba": {"t": (starts[m] + win / 2).round(2).tolist(), "p": z["proba"][m].round(3).tolist()},
            "threshold": float(z["threshold"]), "events": (s.get("findings") or {}).get("events", [])}


@app.get("/sessions/{session_id}/figures/{name}")
def get_figure(session_id: str, name: str, ident: Identity = Depends(require("viewer"))):
    s = _session_or_404(session_id)
    path = (s.get("figures") or {}).get(name)
    if not path:
        raise HTTPException(404, "figure not found")
    return _serve(s, path, f"{name}.png", "image/png")


# ---- async jobs (large files, serverless) -----------------------------------
class UploadRequest(BaseModel):
    filename: str = Field(..., max_length=200)
    patient_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-]{1,64}$")


class JobRequest(BaseModel):
    s3_uri: str = Field(..., max_length=1024)
    patient_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    notes: str = Field("", max_length=100_000)
    literature: bool = True
    narrative: bool = True


@app.post("/uploads")
def create_upload(req: UploadRequest, request: Request, ident: Identity = Depends(require("clinician"))):
    """Step 1 for large files: a presigned S3 PUT URL (API Gateway caps bodies at 10 MB)."""
    suffix = Path(req.filename).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Upload .edf or .npz")
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(req.filename).stem)[:80] or "upload"
    up = get_orchestrator().store.presign_upload(
        f"uploads/{req.patient_id}/{uuid.uuid4().hex[:12]}/{stem}{suffix}")
    if up is None:
        raise HTTPException(501, "direct uploads need S3 storage (set NEURODX_S3_BUCKET); "
                                 "use POST /analyze for local deployments")
    _audit(request, ident, "create_upload", up["s3_uri"], patient_id=req.patient_id)
    return up


def run_job(session_id: str, req: Dict) -> None:
    """Executes a queued job (in-process locally, or inside the worker Lambda)."""
    orch = get_orchestrator()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            local = orch.store.get_file(req["s3_uri"], Path(tmp) / Path(req["s3_uri"]).name)
            orch.run(local, patient_id=req["patient_id"], notes=req.get("notes") or None,
                     literature=req.get("literature", True), narrative=req.get("narrative", True),
                     session_id=session_id)
        except Exception as exc:  # orchestrator already marks failures it sees
            s = orch.memory.get(session_id) or {"session_id": session_id,
                                                "patient_id": req["patient_id"]}
            if s.get("status") != "failed":
                s.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                orch.memory.save(s)
            log.error("job %s failed: %s", session_id, exc)


@app.post("/jobs", status_code=202)
def create_job(req: JobRequest, background: BackgroundTasks, request: Request,
               ident: Identity = Depends(require("clinician"))):
    """Step 2: analyse an uploaded file asynchronously; poll GET /sessions/{id}."""
    from datetime import datetime, timezone

    orch = get_orchestrator()
    if orch.store.kind == "local":
        raise HTTPException(501, "async jobs need S3 storage (set NEURODX_S3_BUCKET)")
    bucket_prefix = f"s3://{orch.settings.s3_bucket}/"
    if not req.s3_uri.startswith(bucket_prefix):
        raise HTTPException(422, "s3_uri must point into the configured bucket")
    sid = uuid.uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()
    orch.memory.save({"session_id": sid, "patient_id": req.patient_id, "status": "queued",
                      "created_at": now, "queued_at": now, "source_uri": req.s3_uri})
    payload = req.model_dump()
    worker = os.environ.get("NEURODX_WORKER_FUNCTION")
    if worker:   # serverless: hand off to the worker Lambda (up to 15 min, no API timeout)
        import boto3
        import json as _json
        boto3.client("lambda").invoke(FunctionName=worker, InvocationType="Event",
                                      Payload=_json.dumps({"session_id": sid, "job": payload}).encode())
    else:        # single container: run after the response is sent
        background.add_task(run_job, sid, payload)
    _audit(request, ident, "create_job", f"session:{sid}", patient_id=req.patient_id, source=req.s3_uri)
    return {"session_id": sid, "status": "queued", "poll": f"/sessions/{sid}"}


@app.get("/monitoring/drift")
def monitoring_drift(sessions: int = 50, ident: Identity = Depends(require("viewer"))):
    """Data / prediction drift vs the training reference + clinician-feedback outcomes."""
    from ..monitoring import MonitoringStore, drift_report, emit_drift_metrics

    orch = get_orchestrator()
    st = orch.settings
    rep = drift_report(st.model_dir / orch.model.name / "reference_profile.npz",
                       MonitoringStore(st.monitoring_dir), orch.model.name, max(1, min(sessions, 1000)),
                       orch.policy.history if orch.policy else None)
    emit_drift_metrics(rep)
    return rep


class EventLabel(BaseModel):
    index: int = Field(..., ge=1, description="1-based event number from the report")
    label: str = Field(..., pattern="^(confirmed|false_alarm)$")


class MissedSeizure(BaseModel):
    onset_sec: float = Field(..., ge=0)
    offset_sec: float = Field(..., gt=0)


class FeedbackIn(BaseModel):
    verdict: str = Field("partial", pattern="^(agree|disagree|partial)$")
    events: List[EventLabel] = []
    missed: List[MissedSeizure] = []
    reviewed_all: bool = False
    reviewer: str = Field("", max_length=120)
    comment: str = Field("", max_length=4000)


@app.post("/sessions/{session_id}/feedback")
def post_feedback(session_id: str, fb: FeedbackIn, request: Request,
                  ident: Identity = Depends(require("clinician"))):
    """Clinician feedback -> updates the adaptive policy (Phase 4)."""
    s = _session_or_404(session_id)
    body = fb.model_dump()
    if ident.method != "none":          # the authenticated user is the reviewer, not a form field
        body["reviewer"] = ident.name or ident.subject
    try:
        r = get_orchestrator().apply_feedback(session_id, body)
        _audit(request, ident, "feedback", f"session:{session_id}", patient_id=s.get("patient_id"),
               verdict=fb.verdict, reward=(r.get("outcome_of_used_setting") or {}).get("reward"))
        return r
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/patients/{patient_id}/policy")
def patient_policy(patient_id: str, ident: Identity = Depends(require("viewer"))):
    if not _PATIENT_RE.match(patient_id):
        raise HTTPException(422, "invalid patient_id")
    orch = get_orchestrator()
    if orch.policy is None:
        raise HTTPException(404, "adaptive policy disabled (NEURODX_ADAPTIVE=0)")
    return {"next_setting": orch.policy.select(patient_id, orch.pool),
            "top_settings": orch.policy.leaderboard(patient_id)}


@app.get("/patients/{patient_id}/sessions")
def patient_sessions(patient_id: str, request: Request, ident: Identity = Depends(require("viewer"))):
    if not _PATIENT_RE.match(patient_id):
        raise HTTPException(422, "invalid patient_id")
    _audit(request, ident, "list_sessions", f"patient:{patient_id}", patient_id=patient_id)
    sessions = get_orchestrator().memory.list_patient(patient_id)
    out = []
    for s in sessions:
        f = s.get("findings") or {}
        fb = [x.get("outcome") or {} for x in s.get("feedback", [])]
        out.append({k: s.get(k) for k in ("session_id", "created_at", "status", "recording_id",
                                           "model", "error")}
                   | {"seizure_detected": f.get("seizure_detected"),
                      "n_events": f.get("n_events"), "peak_probability": f.get("seizure_probability"),
                      "duration_sec": f.get("recording_duration_sec"),
                      "prediction_alarms": len((f.get("prediction") or {}).get("alarms", [])),
                      "reviewed": bool(fb), "feedback_score": fb[-1].get("reward") if fb else None})
    return out


STATIC_DIR = Path(__file__).parent / "static"
if (STATIC_DIR / "index.html").exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")
else:
    @app.get("/app", response_class=HTMLResponse, include_in_schema=False)
    def dashboard_missing():
        return ("<p>Dashboard not built. Run <code>cd frontend && npm ci && npm run build:api</code> "
                "(or use the Docker image).</p>")


@app.get("/me")
def whoami(request: Request):
    i: Identity = request.state.identity
    return {"subject": i.subject, "name": i.name, "role": i.role, "auth": i.method}


@app.get("/audit")
def audit_trail(limit: int = 200, ident: Identity = Depends(require("admin"))):
    """Most recent audit entries (admin only). In AWS the full trail is in CloudWatch Logs."""
    return audit().tail(max(1, min(limit, 5000)))


@app.get("/", response_class=HTMLResponse)
def index():
    """Minimal upload page for the demo (the React dashboard comes in Phase 5)."""
    return """<!DOCTYPE html><html><head><meta charset=utf-8><title>NeuroDx</title>
<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:60px auto;color:#1f2d3d}
input,button{font-size:15px;margin:6px 0}button{padding:8px 18px}#out{margin-top:20px}</style></head>
<body><h1>NeuroDx · EEG seizure detection</h1>
<p><a href="/app/">Open the dashboard →</a> · <a href="/docs">API docs</a></p>
<p>Upload an EEG recording (.edf from CHB-MIT, or .npz) to run the
Data → Analysis → Diagnostics pipeline.</p>
<form id=f><label>Patient ID <input name=patient_id value=demo-patient></label><br>
<input type=file name=file accept=".edf,.npz" required><br>
<textarea name=notes rows=6 style="width:100%" placeholder="Clinical notes (optional)"></textarea><br>
<label><input type=checkbox name=literature value=true checked> Search literature (PubMed)</label><br>
<button>Analyze</button></form>
<div id=out></div>
<script>
f.onsubmit=async e=>{e.preventDefault();out.textContent='Analyzing…';
const fd=new FormData(f);if(!fd.has('literature'))fd.set('literature','false');
const r=await fetch('/analyze',{method:'POST',body:fd});const j=await r.json();
if(!r.ok){out.textContent='Error: '+(j.detail||r.status);return}
const d=j.findings;out.innerHTML='<p><b>'+(d.seizure_detected?'Seizure-like activity detected':'No seizure detected')+
'</b> — '+d.impression.replace(/</g,'&lt;')+'</p><a href="'+j.report_url+'" target=_blank>Open full report →</a>'};
</script><p style="font-size:12px;color:#7b8a99">Research prototype — not a medical device.</p></body></html>"""
