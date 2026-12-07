import json
import threading
import time
from decimal import Decimal

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodx.adaptive import AdaptivePolicy, Arm, make_arms
from neurodx.adaptive.policy import DynamoDBPolicyStore
from neurodx.agents import DataAgent, Orchestrator
from neurodx.agents.data_agent import Segments
from neurodx.api import app as api
from neurodx.api import security
from neurodx.config import AnalysisConfig, Settings
from neurodx.data import make_synthetic_cohort, make_synthetic_recording
from neurodx.evaluation import (benchmark_table, calibrate_threshold, event_counts, lopo_benchmark,
                                score_recordings, summarise)
from neurodx.memory import LocalJSONMemory
from neurodx.prediction import (PredictionConfig, chance_sensitivity, evaluate_alarms,
                                prediction_labels, risk_and_alarms, train_predictor)


# ---- evaluation ------------------------------------------------------------
def _seg(n=300, step=2.0):
    return Segments(X=np.zeros((n, 1, 4), np.float32), starts=np.arange(n) * step, window_sec=4.0,
                    sfreq=1.0, ch_names=["C"], good=np.ones(n, bool), y=np.zeros(n, int))


def test_event_counts_and_summary():
    seg = _seg()                                  # 600 s
    p = np.zeros(300)
    p[50:60] = 0.9                                # 100-124 s: hits seizure 1
    p[200:210] = 0.9                              # 400-424 s: false alarm
    c = event_counts(seg, p, [(102, 130), (500, 520)], 0.5, AnalysisConfig())
    assert (c["seizures"], c["detected"], c["false_alarms"]) == (2, 1, 1)
    assert c["latency"] == [pytest.approx(-2.0)]
    s = summarise([c])
    assert s["sensitivity"] == 0.5 and s["fa_per_hour"] == pytest.approx(1 / (602 / 3600))


def test_calibration_lowers_threshold_for_subtle_seizures():
    seg = _seg()
    p = np.full(300, 0.05)
    p[50:60] = 0.35
    scored = [type("S", (), {"seg": seg, "proba": p, "seizures": [(100, 124)]})()]
    cal = calibrate_threshold(scored)
    assert cal["threshold"] <= 0.3 and len(cal["curve"]) == 7


def test_lopo_benchmark_small():
    recs = make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=300, seed=2)
    rep = lopo_benchmark(recs, ["rf"], {"rf": {"n_estimators": 20}}, max_folds=1)
    r = rep["models"]["rf"]
    assert rep["folds"] == 1 and r["folds"][0]["test_patient"] == "syn00"
    assert r["folds"][0]["val_patient"] != "syn00"          # calibration never sees the test patient
    assert 0 <= r["pooled_calibrated"]["sensitivity"] <= 1
    assert "| rf |" in benchmark_table(rep)
    with pytest.raises(ValueError):
        lopo_benchmark(recs[:2], ["rf"])


def test_eegnet_is_small():
    from neurodx.models import create_model
    m = create_model("eegnet", epochs=1).fit(np.random.randn(16, 18, 1024).astype("float32"),
                                              np.arange(16) % 2)
    assert sum(p.numel() for p in m.net.parameters()) < 5000


def test_training_records_calibrated_threshold(tmp_path, cohort):
    from neurodx.training import train_model
    m = train_model("rf", cohort, tmp_path, n_estimators=20)
    assert m.metrics["calibrated_threshold"] in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


# ---- prediction ------------------------------------------------------------
CFG = PredictionConfig(sph_sec=30, sop_sec=300, interictal_gap_sec=240, smoothing_sec=60)


def test_prediction_labels():
    starts = np.arange(0, 1800, 2.0)
    lab = prediction_labels(starts, 4.0, [(1000, 1040)], CFG)
    ends = starts + 4
    assert set(lab[(ends > 670) & (ends <= 970)]) == {1}                # pre-ictal
    assert set(lab[(ends > 970) & (starts < 1280)]) == {-1}             # SPH, ictal, post-ictal excluded
    assert lab[0] == 0 and lab[-1] == 0                                 # far away: inter-ictal


def test_alarms_refractory_and_evaluation():
    seg = _seg(900)                                                     # 1800 s
    p = np.zeros(900)
    p[300:330] = 1.0                                                    # risk rises ~600-660 s
    risk, alarms = risk_and_alarms(seg, p, CFG)
    assert np.all(np.diff(risk[:300]) == 0)                             # causal: flat before the rise
    assert len(alarms) == 1                                             # refractory suppresses repeats
    ev = evaluate_alarms(alarms, [(alarms[0] + 100, alarms[0] + 140), (1700, 1720)], 1800, CFG)
    assert ev["predicted"] == 1 and ev["false_alarms"] == 0 and ev["sensitivity"] == 0.5
    ev = evaluate_alarms(alarms, [(alarms[0] + 10, alarms[0] + 40)], 1800, CFG)   # inside the SPH
    assert ev["predicted"] == 0 and ev["false_alarms"] == 1
    assert chance_sensitivity(1.0, 1800) == pytest.approx(1 - np.exp(-0.5))
    ev = evaluate_alarms(alarms, [], 1800, CFG)                          # seizure-free recording
    assert ev["false_alarms"] == 1 and ev["interictal_hours"] == 0.5 and np.isnan(ev["sensitivity"])


def test_seizure_free_recording_is_evaluated():
    from neurodx.prediction import predict_recording

    class M:
        name = "m"
        def predict_proba(self, X):
            return np.ones(len(X))
    out = predict_recording(M(), _seg(300), CFG, [])
    assert out["evaluation"]["false_alarms"] >= 1 and out["evaluation"]["seizures"] == 0


def test_predictor_learns_signature_but_not_noise(tmp_path):
    with_sig = make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=1500,
                                     seed=3, preictal_sec=330)
    m = train_predictor("rf", with_sig, tmp_path / "a", cfg=CFG, test_patients=["syn02"], n_estimators=60)
    assert (tmp_path / "a" / "prediction" / "rf" / "meta.json").exists()
    no_sig = make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=1500, seed=3)
    m0 = train_predictor("rf", no_sig, tmp_path / "b", cfg=CFG, test_patients=["syn02"], n_estimators=60)
    sig, ctrl = m.metrics["test_windows"]["auroc"], m0.metrics["test_windows"]["auroc"]
    assert sig > 0.55 and sig > ctrl + 0.08, (sig, ctrl)       # learns the signal, not noise


def test_pipeline_reports_prediction(tmp_path, rf_model):
    s = Settings()
    for attr in ("report_dir", "memory_dir", "model_dir", "monitoring_dir", "literature_cache"):
        setattr(s, attr, tmp_path / attr)
    s.policy_path, s.feedback_path, s.literature_sources = tmp_path / "p.json", tmp_path / "f.jsonl", ""
    recs = make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=1500, seed=3,
                                 preictal_sec=330)
    train_predictor("rf", recs, s.model_dir, cfg=CFG, n_estimators=40)
    orch = Orchestrator(s, model=rf_model, memory=LocalJSONMemory(s.memory_dir))
    sess = orch.run(make_synthetic_recording(duration_sec=1500, n_seizures=1, seed=9, preictal_sec=330),
                    patient_id="pp", narrative=False)
    f = sess["findings"]
    assert "prediction" in f and "risk" not in f["prediction"] and "evaluation" in f["prediction"]
    assert "risk" in sess["figures"] and "Seizure prediction" in open(sess["report_html"]).read()
    assert any(st["agent"] == "prediction" for st in sess["steps"])


# ---- policy on DynamoDB ----------------------------------------------------------
class FakeTable:
    """Implements the DynamoDB calls the store uses, incl. atomic ADD."""

    def __init__(self):
        self.items, self.lock = {}, threading.Lock()

    def get_item(self, Key):
        it = self.items.get(Key["pk"])
        return {"Item": dict(it)} if it else {}

    def update_item(self, Key, UpdateExpression, ExpressionAttributeNames, ExpressionAttributeValues):
        assert UpdateExpression.startswith("ADD ")
        with self.lock:
            it = self.items.setdefault(Key["pk"], {"pk": Key["pk"]})
            for part in UpdateExpression[4:].split(", "):
                n, v = part.split(" ")
                name, val = ExpressionAttributeNames[n], ExpressionAttributeValues[v]
                it[name] = it.get(name, Decimal(0)) + Decimal(val)

    def put_item(self, Item):
        self.items[Item["pk"]] = Item

    def scan(self, FilterExpression=None, **kw):
        return {"Items": [i for k, i in self.items.items() if k.startswith("history#")]}


class FakeResource:
    def __init__(self):
        self.t = FakeTable()

    def Table(self, name):
        return self.t


def test_dynamodb_policy_store_concurrent_updates_are_not_lost():
    res = FakeResource()
    arms = make_arms(["rf"])
    key = Arm("rf", 0.3, 3).key

    def worker():
        pol = AdaptivePolicy(arms, Arm("rf", 0.5, 3), store=DynamoDBPolicyStore("t", "us-east-1", resource=res))
        for _ in range(25):
            pol.update("p1", {key: 1.0})

    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    pol = AdaptivePolicy(arms, Arm("rf", 0.5, 3), store=DynamoDBPolicyStore("t", "us-east-1", resource=res))
    stats, counts = pol.store.scopes(["global", "patient:p1"])
    assert counts == {"global": 100, "patient:p1": 100}          # 4 hosts x 25 updates, none lost
    assert stats["patient:p1"][key] == [100.0, 0.0]
    assert pol.select("p1")["arm_key"] == key
    assert len(pol.history) == 100


# ---- security ----------------------------------------------------------------------
@pytest.fixture
def jwt_env(monkeypatch):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    iss = "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_TEST"

    class FakeJWKS:
        def get_signing_key_from_jwt(self, token):
            return type("K", (), {"key": key.public_key()})()

    monkeypatch.setenv("NEURODX_JWT_ISSUER", iss)
    monkeypatch.setenv("NEURODX_JWT_AUDIENCE", "client123")
    monkeypatch.delenv("NEURODX_API_KEY", raising=False)
    monkeypatch.setitem(security._jwks_clients, iss, FakeJWKS())

    def token(groups=(), sub="u1", aud="client123", exp=3600, **extra):
        claims = {"sub": sub, "iss": iss, "exp": int(time.time()) + exp, "cognito:groups": list(groups),
                  "email": f"{sub}@hospital.example", **extra}
        if aud:
            claims["aud"] = aud
        return jwt.encode(claims, key, algorithm="RS256")
    return token


@pytest.fixture
def client(tmp_path, rf_model):
    s = Settings()
    for attr in ("report_dir", "memory_dir", "model_dir", "monitoring_dir", "literature_cache"):
        setattr(s, attr, tmp_path / attr)
    s.policy_path, s.feedback_path, s.literature_sources = tmp_path / "p.json", tmp_path / "f.jsonl", ""
    orch = Orchestrator(s, model=rf_model, memory=LocalJSONMemory(s.memory_dir))
    api.set_orchestrator(orch)
    yield TestClient(api.app), orch
    api.set_orchestrator(None)


def test_jwt_roles_and_audit(jwt_env, client, recording, _isolated_audit):
    c, orch = client
    sess = orch.run(recording, patient_id="p1", narrative=False)
    sid = sess["session_id"]
    assert c.get(f"/sessions/{sid}").status_code == 401                          # no token
    viewer = {"Authorization": f"Bearer {jwt_env(['viewer'], sub='v1')}"}
    clin = {"Authorization": f"Bearer {jwt_env(['clinician'], sub='c1')}"}
    admin = {"Authorization": f"Bearer {jwt_env(['admin'], sub='a1')}"}
    assert c.get("/me", headers=clin).json() == {"subject": "c1", "name": "c1@hospital.example",
                                                 "role": "clinician", "auth": "jwt"}
    assert c.get(f"/sessions/{sid}", headers=viewer).status_code == 200
    assert c.post(f"/sessions/{sid}/feedback", json={"verdict": "agree"}, headers=viewer).status_code == 403
    r = c.post(f"/sessions/{sid}/feedback", json={"verdict": "agree", "reviewer": "someone-else"}, headers=clin)
    assert r.status_code == 200
    assert orch.memory.get(sid)["feedback"][0]["reviewer"] == "c1@hospital.example"   # not spoofable
    assert c.get("/audit", headers=clin).status_code == 403
    trail = c.get("/audit", headers=admin).json()
    actions = [(e["action"], e["actor"], e["outcome"]) for e in trail]
    assert ("view_session", "v1", "ok") in actions and ("feedback", "c1", "ok") in actions
    assert ("denied", "v1", "forbidden") in actions
    # bad tokens
    assert c.get("/me", headers={"Authorization": f"Bearer {jwt_env(exp=-10)}"}).status_code == 401
    assert c.get("/me", headers={"Authorization": f"Bearer {jwt_env(aud='other')}"}).status_code == 401
    # Cognito access tokens: no aud, client_id instead
    ok = jwt_env(["viewer"], aud=None, client_id="client123")
    assert c.get("/me", headers={"Authorization": f"Bearer {ok}"}).status_code == 200
    bad = jwt_env(["viewer"], aud=None, client_id="evil")
    assert c.get("/me", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_api_key_from_secrets_manager_and_rate_limit(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("NEURODX_API_KEY_SECRET", "neurodx/api-key")
    monkeypatch.delenv("NEURODX_JWT_ISSUER", raising=False)

    class FakeSM:
        def get_secret_value(self, SecretId):
            assert SecretId == "neurodx/api-key"
            return {"SecretString": json.dumps({"api_key": "from-secrets-manager"})}
    import boto3
    monkeypatch.setattr(boto3, "client", lambda name, **kw: FakeSM())
    security._secret_cache.clear()
    h = {"X-API-Key": "from-secrets-manager"}
    assert c.get("/me", headers=h).json()["role"] == "clinician"
    assert c.get("/me", headers={"X-API-Key": "nope"}).status_code == 401
    monkeypatch.setattr(api, "_limiter", security.RateLimiter("2/minute"))
    body = {"filename": "a.edf", "patient_id": "p"}
    codes = [c.post("/uploads", json=body, headers=h).status_code for _ in range(3)]
    assert codes[:2] == [501, 501] and codes[2] == 429                          # 3rd POST throttled
    assert c.get("/me", headers=h).status_code == 200                           # GETs not limited


def test_rate_limiter_window():
    rl = security.RateLimiter("2/second")
    assert rl.allow("a") is None and rl.allow("a") is None and rl.allow("a") > 0
    assert rl.allow("b") is None                                                 # per identity


def test_eeg_endpoint_and_patient_summary(client, recording):
    c, orch = client
    s = orch.run(recording, patient_id="pe", narrative=False)
    sid = s["session_id"]
    r = c.get(f"/sessions/{sid}/eeg?start=100&duration=10&max_points=500").json()
    assert r["channels"][0] == "FP1-F7" and len(r["data"]) == 18
    assert len(r["data"][0]) <= 500 and r["sfreq"] < 256 and r["start"] == 100
    assert r["total_duration"] == pytest.approx(300, abs=1) and r["proba"]["t"]
    clamp = c.get(f"/sessions/{sid}/eeg?start=99999&duration=10").json()
    assert clamp["start"] == pytest.approx(r["total_duration"] - 10)
    rows = c.get("/patients/pe/sessions").json()
    assert rows[0]["n_events"] >= 1 and rows[0]["peak_probability"] > 0.5 and rows[0]["reviewed"] is False
    assert c.get("/health").json()["storage"] == "local"


def test_cached_lopo_matches_direct(tmp_path):
    from neurodx.evaluation import lopo_benchmark_cached
    from neurodx.feature_cache import build_cache
    recs = make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=300, seed=2)
    cached = build_cache(recs, tmp_path, workers=1)
    assert len(cached) == 3 and cached[0].features.shape[1] == 18 * 12
    again = build_cache(recs, tmp_path, workers=1)                 # served from disk
    np.testing.assert_array_equal(again[0].features, cached[0].features)
    rep = lopo_benchmark_cached(cached, ["rf"], {"rf": {"n_estimators": 30, "n_jobs": 1}}, max_folds=2)
    f = rep["models"]["rf"]["folds"]
    assert [x["test_patient"] for x in f] == ["syn00", "syn01"] and all(x["val_patient"] != x["test_patient"] for x in f)
    assert rep["models"]["rf"]["pooled_calibrated"]["sensitivity"] >= 0.5
    with pytest.raises(ValueError):
        lopo_benchmark_cached(cached, ["cnn"])
    ck = tmp_path / "ck.json"                                       # resumable
    a = lopo_benchmark_cached(cached, ["rf"], {"rf": {"n_estimators": 30, "n_jobs": 1}}, max_folds=1, checkpoint=str(ck))
    b = lopo_benchmark_cached(cached, ["rf"], {"rf": {"n_estimators": 30, "n_jobs": 1}}, max_folds=2, checkpoint=str(ck))
    assert b["models"]["rf"]["folds"][0] == a["models"]["rf"]["folds"][0] and len(b["models"]["rf"]["folds"]) == 2
    assert "auroc" in b["models"]["rf"]["window"]


SUMMARY = """File Name: chb77_01.edf
File Start Time: 22:30:00
File End Time: 23:30:00
Number of Seizures in File: 0

File Name: chb77_02.edf
File Start Time: 23:30:05
File End Time: 24:30:05
Number of Seizures in File: 0

File Name: chb77_03.edf
File Start Time: 00:30:10
File End Time: 1:30:10
Number of Seizures in File: 1
Seizure Start Time: 100 seconds
Seizure End Time: 140 seconds
"""


def test_parse_file_times_handles_midnight_and_24h_stamps():
    from neurodx.prediction_patient import parse_file_times
    t = parse_file_times(SUMMARY)
    assert t["chb77_01.edf"] == (81000.0, 84600.0)
    assert t["chb77_02.edf"] == (84605.0, 88205.0)                 # "24:30:05" stays on the same clock
    assert t["chb77_03.edf"][0] == pytest.approx(88210.0)           # 00:30:10 next day
    starts = [v[0] for v in t.values()]
    assert starts == sorted(starts)


def test_patient_specific_prediction_protocol(tmp_path):
    from neurodx.feature_cache import build_cache
    from neurodx.prediction_patient import build_timeline, patient_lso

    cfg = PredictionConfig(sph_sec=30, sop_sec=300, smoothing_sec=60)
    recs, lines = [], []
    for i in range(6):                                              # 6 consecutive 30-min files
        r = make_synthetic_recording(duration_sec=1800, n_seizures=1 if i % 2 else 0, seed=50 + i,
                                     preictal_sec=330, recording_id=f"chb77_{i + 1:02d}")
        r.meta["patient_id"] = "chb77"
        recs.append(r)
        h0 = i * 1800
        lines.append(f"File Name: chb77_{i + 1:02d}.edf\nFile Start Time: {10 + h0 // 3600}:{(h0 % 3600) // 60:02d}:00\n"
                     f"File End Time: {10 + (h0 + 1800) // 3600}:{((h0 + 1800) % 3600) // 60:02d}:00\n")
    (tmp_path / "s.txt").write_text("\n".join(lines))
    tl = build_timeline(build_cache(recs, tmp_path / "c", workers=1), tmp_path / "s.txt")
    assert len(tl.seizures) == 3 and np.all(np.diff(tl.t) > 0)
    r = patient_lso(tl, cfg, "rf", lead_gap_sec=600, interictal_gap_sec=300,
                    model_params={"n_estimators": 60, "n_jobs": 1})
    assert r["status"] == "ok" and r["evaluated_seizures"] >= 2
    assert 0 <= r["sensitivity"] <= 1 and r["interictal_hours"] > 0 and 0 <= r["p_value_vs_chance"] <= 1
    assert r["window_auroc"] > 0.6                                  # learns the injected signature
