import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodx.agents import AnalysisAgent, KnowledgeAgent, Orchestrator
from neurodx.agents.data_agent import Segments
from neurodx.api import app as api
from neurodx.config import Settings
from neurodx.data.recording import save_npz
from neurodx.knowledge.sources import PubMedSource
from neurodx.memory import LocalJSONMemory
from test_knowledge import FakeHttp


def make_orch(settings, model, sources=None):
    ka = KnowledgeAgent(sources if sources is not None else [PubMedSource(FakeHttp(), min_interval=0)])
    return Orchestrator(settings, model=model, memory=LocalJSONMemory(settings.memory_dir),
                        knowledge_agent=ka)


class _FixedModel:
    """Stub that returns preset probabilities, to test event logic in isolation."""
    name = "stub"
    metrics = {}

    def __init__(self, p):
        self.p = np.asarray(p, float)

    def predict_proba(self, X):
        return self.p[: len(X)]


def _segments(n):
    return Segments(X=np.random.default_rng(0).standard_normal((n, 18, 64)).astype(np.float32),
                    starts=np.arange(n) * 2.0, window_sec=4.0, sfreq=16.0,
                    ch_names=[f"C{i}" for i in range(18)], good=np.ones(n, bool))


def test_event_detection_merges_and_filters():
    p = np.zeros(60)
    p[10:20] = 0.95        # 20s event
    p[22:26] = 0.9         # close by -> merged
    p[45] = 0.99           # single spike -> removed (too short)
    agent = AnalysisAgent(_FixedModel(p))
    agent.cfg.smoothing_windows = 1
    res = agent.run(_segments(60))
    assert len(res.events) == 1
    ev = res.events[0]
    assert ev.onset_sec == 20.0 and ev.offset_sec == 54.0
    assert res.seizure_detected and res.seizure_probability == pytest.approx(0.99)


def test_bad_quality_windows_are_ignored():
    p = np.full(30, 0.99)
    seg = _segments(30)
    seg.good[:] = False
    res = AnalysisAgent(_FixedModel(p)).run(seg)
    assert not res.events


@pytest.fixture
def settings(tmp_path):
    s = Settings()
    s.report_dir = tmp_path / "reports"
    s.memory_dir = tmp_path / "sessions"
    s.model_dir = tmp_path / "models"
    s.policy_path = tmp_path / "policy.json"
    s.feedback_path = tmp_path / "feedback.jsonl"
    s.literature_cache = tmp_path / "litcache"
    s.monitoring_dir = tmp_path / "monitoring"
    return s


def test_orchestrator_end_to_end(settings, rf_model, recording):
    orch = make_orch(settings, rf_model)
    session = orch.run(recording, patient_id="p1", notes="Patient has aura. Denies fever.")
    assert session["status"] == "completed"
    f = session["findings"]
    assert f["seizure_detected"]
    assert f["agreement"]["detected"] == 1 and f["agreement"]["false_alarms"] == 0
    assert [s["agent"] for s in session["steps"]] == ["data_agent", "analysis_agent", "nlp_agent",
                                                      "knowledge_agent", "report_agent",
                                                      "diagnostics_agent"]
    assert f["narrative"]["writer"] == "template"
    assert open(session["report_pdf"], "rb").read(4) == b"%PDF"
    assert "plotly" in open(session["interactive_html"]).read()
    assert f["clinical_notes"]["symptoms"] == ["aura"] and f["clinical_notes"]["negated"] == ["fever"]
    assert f["literature"]["status"] == "ok" and f["literature"]["evidence"]
    html = open(session["report_html"]).read()
    assert "NOT a medical diagnosis" in html and "data:image/png;base64" in html
    assert "Clinical notes" in html and "Related literature" in html and "PMID:111" in html
    report = json.load(open(session["report_json"]))
    assert report["patient_id"] == "p1"
    # persisted to memory
    assert orch.memory.get(session["session_id"])["status"] == "completed"
    assert len(orch.memory.list_patient("p1")) == 1


def test_orchestrator_records_failures(settings, rf_model):
    from neurodx.data.recording import EEGRecording
    orch = make_orch(settings, rf_model)
    bad = EEGRecording(np.zeros((2, 256 * 10)), 256.0, ["X1", "X2"], recording_id="bad")
    with pytest.raises(ValueError):
        orch.run(bad, patient_id="p2")
    [s] = orch.memory.list_patient("p2")
    assert s["status"] == "failed" and "expected channels" in s["error"]


def test_api_flow(settings, rf_model, recording, tmp_path):
    api.set_orchestrator(make_orch(settings, rf_model))
    try:
        client = TestClient(api.app)
        assert client.get("/health").json()["status"] == "ok"
        path = save_npz(recording, tmp_path / "upload.npz")
        with open(path, "rb") as fh:
            r = client.post("/analyze", files={"file": ("upload.npz", fh)},
                            data={"patient_id": "api-patient", "literature": "false",
                                  "notes": "Generalized tonic-clonic seizure. On keppra."})
        assert r.status_code == 200, r.text
        assert "literature" not in r.json()["findings"]
        assert r.json()["findings"]["clinical_notes"]["medications"] == ["levetiracetam"]
        sid = r.json()["session_id"]
        assert r.json()["findings"]["seizure_detected"]
        assert client.get(f"/sessions/{sid}").json()["patient_id"] == "api-patient"
        assert "Automated EEG Seizure Detection Report" in client.get(f"/sessions/{sid}/report").text
        assert client.get(f"/sessions/{sid}/figures/timeline").headers["content-type"] == "image/png"
        assert client.get("/patients/api-patient/sessions").json()[0]["session_id"] == sid
        # validation
        assert client.post("/analyze", files={"file": ("x.txt", b"hi")}).status_code == 415
        with open(path, "rb") as fh:
            assert client.post("/analyze", files={"file": ("u.npz", fh)},
                               data={"patient_id": "../etc"}).status_code == 422
        assert client.get(f"/sessions/{sid}/report.pdf").headers["content-type"] == "application/pdf"
        assert client.get(f"/sessions/{sid}/interactive").status_code == 200
        # specs.md endpoint
        with open(path, "rb") as fh:
            v1 = client.post("/api/v1/analyze-eeg?patient_id=spec-p", files={"file": ("u.npz", fh)})
        assert v1.status_code == 200, v1.text
        assert v1.json()["seizure_detected"] and v1.json()["report_path"].endswith("report.pdf")
        assert client.get("/sessions/doesnotexist").status_code == 404
        assert client.get("/sessions/..%2F..%2Fetc").status_code == 404
    finally:
        api.set_orchestrator(None)


def test_eeg_only_and_literature_unavailable(settings, rf_model, recording):
    def down(url, params):
        raise OSError("offline")
    orch = make_orch(settings, rf_model, sources=[PubMedSource(down, min_interval=0)])
    s = orch.run(recording, patient_id="p3")
    assert "clinical_notes" not in s["findings"]
    assert s["findings"]["literature"]["status"] == "unavailable"
    assert "Literature search unavailable" in open(s["report_html"]).read()
