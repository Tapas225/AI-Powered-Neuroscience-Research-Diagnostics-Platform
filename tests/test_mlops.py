import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodx.agents import Orchestrator
from neurodx.api import app as api
from neurodx.config import CHBMIT_CHANNELS, Settings
from neurodx.data import make_synthetic_recording
from neurodx.memory import LocalJSONMemory
from neurodx.monitoring import (MONITOR_FEATURES, MonitoringStore, drift_report, psi,
                                save_reference, window_profile)
from neurodx.observability import JsonFormatter, emf, session_metrics
from neurodx.storage import S3Store


# ---- observability ---------------------------------------------------------
def test_emf_record(capsys):
    rec = emf({"Latency": 1.5}, {"Model": "rf"}, {"Latency": "Seconds"})
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line == rec and line["Model"] == "rf" and line["Latency"] == 1.5
    cw = line["_aws"]["CloudWatchMetrics"][0]
    assert cw["Namespace"] == "NeuroDx" and cw["Dimensions"] == [["Model"]]
    assert cw["Metrics"] == [{"Name": "Latency", "Unit": "Seconds"}]


def test_session_metrics(capsys):
    rec = session_metrics({"session_id": "s", "status": "completed", "model": "rf",
                           "steps": [{"agent": "data_agent", "seconds": 0.5}],
                           "findings": {"seizure_detected": True, "seizure_probability": 0.9,
                                        "n_events": 2, "windows_rejected_quality": 1}})
    assert rec["SeizureDetected"] == 1.0 and rec["Events"] == 2.0 and rec["data_agent_seconds"] == 0.5


def test_json_formatter():
    r = logging.LogRecord("neurodx.x", logging.INFO, "", 0, "hello %s", ("w",), None)
    r.request_id = "abc"
    out = json.loads(JsonFormatter().format(r))
    assert out["msg"] == "hello w" and out["request_id"] == "abc" and out["level"] == "INFO"


# ---- drift -----------------------------------------------------------------
def test_psi_behaviour():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 3000)
    assert psi(a, rng.normal(0, 1, 3000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 3000)) > 0.25


def test_window_profile_ignores_missing_channels():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 18, 1024))
    X2 = X.copy()
    X2[:, 9:] = 0                                      # half the montage missing
    p1, p2 = window_profile(X, 256.0), window_profile(X2, 256.0)
    assert p1.shape == (20, len(MONITOR_FEATURES))
    np.testing.assert_allclose(p1, p2, rtol=0.2, atol=0.05)


def _profile(rec):
    from neurodx.agents import DataAgent
    seg = DataAgent()(rec)
    return window_profile(seg.X[seg.good], 256.0, scale=seg.scale), len(seg)


def test_drift_report(tmp_path, dataset):
    rng = np.random.default_rng(0)
    ref = save_reference(tmp_path, dataset.profile, rng.random(500) * 0.2)
    store = MonitoringStore(tmp_path / "mon")
    assert drift_report(ref, store, "rf")["status"] == "insufficient_data"
    # same kind of data -> stable
    prof, n = _profile(make_synthetic_recording(duration_sec=600, seed=2))
    store.add("a", "rf", prof, rng.random(n) * 0.2, "t")
    rep = drift_report(ref, store, "rf")
    assert rep["status"] == "stable", rep
    # amplifier gain x4 (e.g. a new site / wrong units) -> amplitude features drift
    rec = make_synthetic_recording(duration_sec=600, seed=3)
    rec.data *= 4
    prof, n = _profile(rec)
    store.add("b", "rf", prof, rng.random(n) * 0.2, "t")
    rep = drift_report(ref, store, "rf", n_sessions=1)
    assert rep["status"] == "drift"
    assert rep["features"]["line_length"]["status"] == "drift"
    assert rep["features"]["rel_alpha"]["status"] == "stable"       # spectrum shape unchanged
    assert rep["prediction"]["status"] == "stable" and rep["sessions"] == 1
    # the model suddenly flags most windows -> prediction drift
    store.add("c", "rf", _profile(make_synthetic_recording(duration_sec=600, seed=4))[0],
              np.full(n, 0.9), "t")
    assert drift_report(ref, store, "rf", n_sessions=1)["prediction"]["status"] == "drift"
    assert drift_report(tmp_path / "missing.npz", store, "rf")["status"] == "no_reference"


# ---- storage ---------------------------------------------------------------
class FakeS3:
    def __init__(self):
        self.uploads = []

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        self.uploads.append((bucket, key, ExtraArgs))

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://signed/{Params['Bucket']}/{Params['Key']}?exp={ExpiresIn}"


def test_s3_store(tmp_path):
    (tmp_path / "report.pdf").write_bytes(b"%PDF")
    (tmp_path / "a.png").write_bytes(b"x")
    fake = FakeS3()
    st = S3Store("bkt", "eu-central-1", prefix="neurodx", client=fake)
    uris = st.put_dir(tmp_path, "reports/p1/s1")
    assert uris["report.pdf"] == "s3://bkt/neurodx/reports/p1/s1/report.pdf"
    assert fake.uploads[1][2] == {"ServerSideEncryption": "AES256", "ContentType": "application/pdf"}
    assert st.presign(uris["report.pdf"]).startswith("https://signed/bkt/neurodx/reports/p1/s1/report.pdf")
    assert st.presign("s3://other/x") is None


# ---- end to end: training reference, monitoring, S3, API auth ---------------
@pytest.fixture
def settings(tmp_path):
    s = Settings()
    for attr in ("report_dir", "memory_dir", "model_dir", "literature_cache", "monitoring_dir"):
        setattr(s, attr, tmp_path / attr)
    s.policy_path, s.feedback_path = tmp_path / "policy.json", tmp_path / "fb.jsonl"
    s.literature_sources = ""
    return s


def test_training_writes_reference_and_version(settings, cohort):
    from neurodx.training import train_model
    m = train_model("rf", cohort, settings.model_dir, n_estimators=20)
    d = settings.model_dir / "rf"
    assert (d / "reference_profile.npz").exists()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["version"].startswith("rf-") and meta["metrics"]["neurodx_version"]
    assert m.metrics["test"]["accuracy"] > 0.8


def test_api_auth_ready_and_s3_fallback(settings, rf_model, recording, monkeypatch, tmp_path):
    orch = Orchestrator(settings, model=rf_model, memory=LocalJSONMemory(settings.memory_dir))
    fake = FakeS3()
    orch.store = S3Store("bkt", "us-east-1", client=fake)
    api.set_orchestrator(orch)
    monkeypatch.setenv("NEURODX_API_KEY", "s3cret")
    try:
        c = TestClient(api.app)
        assert c.get("/health").status_code == 200                       # public
        assert c.get("/ready").json()["ready"] is True
        assert c.get("/patients/x/sessions").status_code == 401
        assert c.get("/patients/x/sessions", headers={"X-API-Key": "wrong"}).status_code == 401
        h = {"X-API-Key": "s3cret"}
        s = orch.run(recording, patient_id="p9", narrative=False)
        assert s["s3"]["reports"]["report.pdf"].startswith("s3://bkt/reports/p9/")
        assert any(k.endswith("report.html") for _, k, _ in fake.uploads)
        assert len(list(settings.monitoring_dir.glob("*.npz"))) == 1   # monitoring sample saved
        r = c.get(f"/sessions/{s['session_id']}/report", headers=h)
        assert r.status_code == 200 and r.headers["x-request-id"]
        # simulate a stateless host: local file gone -> presigned redirect
        import os
        os.remove(s["report_pdf"])
        r = c.get(f"/sessions/{s['session_id']}/report.pdf", headers=h, follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"].startswith("https://signed/bkt/")
        assert c.get("/monitoring/drift", headers=h).json()["status"] == "no_reference"
    finally:
        api.set_orchestrator(None)


class FakeS3Full(FakeS3):
    """Adds download + presigned PUT, backed by local files."""

    def __init__(self, objects):
        super().__init__()
        self.objects = objects          # key -> local path

    def download_file(self, bucket, key, path):
        import shutil
        shutil.copy(self.objects[key], path)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://signed/{op}/{Params['Bucket']}/{Params['Key']}"


def test_async_upload_and_job_flow(settings, rf_model, recording, tmp_path):
    from neurodx.data.recording import save_npz
    npz = save_npz(recording, tmp_path / "big.npz")
    fake = FakeS3Full({"uploads/p1/abc/big.npz": npz})
    orch = Orchestrator(settings, model=rf_model, memory=LocalJSONMemory(settings.memory_dir))
    orch.store = S3Store("bkt", "us-east-1", client=fake)
    orch.settings.s3_bucket = "bkt"
    api.set_orchestrator(orch)
    try:
        c = TestClient(api.app)
        up = c.post("/uploads", json={"filename": "big.npz", "patient_id": "p1"}).json()
        assert up["method"] == "PUT" and up["url"].startswith("https://signed/put_object/bkt/uploads/p1/")
        assert c.post("/uploads", json={"filename": "x.exe", "patient_id": "p1"}).status_code == 415
        assert c.post("/jobs", json={"s3_uri": "s3://other/x.npz", "patient_id": "p1"}).status_code == 422
        r = c.post("/jobs", json={"s3_uri": "s3://bkt/uploads/p1/abc/big.npz", "patient_id": "p1",
                                  "narrative": False, "literature": False})
        assert r.status_code == 202
        sid = r.json()["session_id"]
        s = c.get(f"/sessions/{sid}").json()          # TestClient runs background tasks inline
        assert s["status"] == "completed" and s["findings"]["seizure_detected"]
        assert s["queued_at"] and s["s3"]["reports"]["report.html"].startswith("s3://bkt/reports/p1/")
        # a job whose file is missing ends as failed, not stuck in "queued"
        r = c.post("/jobs", json={"s3_uri": "s3://bkt/uploads/p1/missing.npz", "patient_id": "p1"})
        assert c.get(f"/sessions/{r.json()['session_id']}").json()["status"] == "failed"
    finally:
        api.set_orchestrator(None)


def test_local_deployment_rejects_async_endpoints(settings, rf_model):
    api.set_orchestrator(Orchestrator(settings, model=rf_model, memory=LocalJSONMemory(settings.memory_dir)))
    try:
        c = TestClient(api.app)
        assert c.post("/uploads", json={"filename": "a.edf", "patient_id": "p"}).status_code == 501
        assert c.post("/jobs", json={"s3_uri": "s3://b/a.edf", "patient_id": "p"}).status_code == 501
    finally:
        api.set_orchestrator(None)


def test_lambda_entry_points(settings, rf_model, monkeypatch):
    import importlib
    import os
    saved = dict(os.environ)
    try:
        lh = importlib.import_module("neurodx.api.lambda_handler")
        api.set_orchestrator(Orchestrator(settings, model=rf_model,
                                          memory=LocalJSONMemory(settings.memory_dir)))
        event = {"version": "2.0", "routeKey": "$default", "rawPath": "/health", "rawQueryString": "",
                 "headers": {"host": "api.example.com"}, "isBase64Encoded": False,
                 "requestContext": {"http": {"method": "GET", "path": "/health", "sourceIp": "1.2.3.4",
                                             "protocol": "HTTP/1.1", "userAgent": "t"},
                                    "stage": "$default", "requestId": "r", "accountId": "1",
                                    "apiId": "a", "domainName": "api.example.com",
                                    "domainPrefix": "api", "time": "", "timeEpoch": 0}}
        r = lh.handler(event, None)
        assert r["statusCode"] == 200 and json.loads(r["body"])["status"] == "ok"
        assert lh.drift()["status"] == "no_reference"
    finally:
        api.set_orchestrator(None)
        os.environ.clear()
        os.environ.update(saved)
