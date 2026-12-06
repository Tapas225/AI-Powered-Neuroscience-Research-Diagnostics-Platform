import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodx.adaptive import (AdaptivePolicy, Arm, Feedback, counterfactual_rewards,
                              labels_from_feedback, make_arms, score_detections)
from neurodx.adaptive.feedback import merge_intervals
from neurodx.adaptive.simulate import simulated_feedback
from neurodx.agents import Orchestrator
from neurodx.api import app as api
from neurodx.config import AnalysisConfig, Settings
from neurodx.curriculum import successive_halving
from neurodx.data import make_synthetic_recording
from neurodx.memory import LocalJSONMemory

EVENTS = [{"onset_sec": 100.0, "offset_sec": 140.0}, {"onset_sec": 300.0, "offset_sec": 320.0}]


# ---- reward & labels ------------------------------------------------------
def test_score_detections():
    pos, neg = [(100, 140), (500, 540)], [(300, 320)]
    r = score_detections([(110, 130), (300, 320), (700, 710)], pos, neg, reviewed_all=False)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)        # 700s: unknown, not counted
    assert r["reward"] == pytest.approx(1 / (1 + 1 + 2))
    r = score_detections([(110, 130), (300, 320), (700, 710)], pos, neg, reviewed_all=True)
    assert r["fp"] == 2
    assert score_detections([], [], [], True)["reward"] == 1.0   # nothing to find, nothing flagged


def test_labels_from_feedback():
    fb = Feedback("s", "disagree", events=[{"index": 1, "label": "confirmed"},
                                           {"index": 2, "label": "false_alarm"}],
                  missed=[{"onset_sec": 500, "offset_sec": 540}])
    pos, neg, reviewed = labels_from_feedback(fb, EVENTS)
    assert pos == [(100.0, 140.0), (500.0, 540.0)] and neg == [(300.0, 320.0)] and not reviewed
    pos, neg, reviewed = labels_from_feedback(Feedback("s", "agree"), EVENTS)
    assert len(pos) == 2 and reviewed


def test_feedback_validation():
    with pytest.raises(ValueError, match="needs details"):
        Feedback("s", "disagree").validate(2)
    with pytest.raises(ValueError, match="between 1 and 2"):
        Feedback("s", "partial", events=[{"index": 3, "label": "confirmed"}]).validate(2)
    with pytest.raises(ValueError):
        Feedback("s", "partial", events=[{"index": 1, "label": "maybe"}]).validate(2)


def test_merge_intervals():
    assert merge_intervals([(10, 20), (25, 30), (60, 70)], gap=10) == [(10, 30), (60, 70)]


def test_simulated_feedback():
    fb = simulated_feedback(EVENTS, [(105, 150), (800, 830)])
    assert fb["events"] == [{"index": 1, "label": "confirmed"}, {"index": 2, "label": "false_alarm"}]
    assert fb["missed"] == [{"onset_sec": 800, "offset_sec": 830}] and fb["verdict"] == "disagree"


# ---- policy ---------------------------------------------------------------
def test_policy_defaults_then_personalises(tmp_path):
    default = Arm("rf", 0.5, 3)
    arms = make_arms(["rf"])
    pol = AdaptivePolicy(arms, default, tmp_path / "p.json")
    d = pol.select("p1")
    assert d["is_default"] and "no feedback" in d["reason"]
    low = Arm("rf", 0.3, 3).key
    for _ in range(3):  # low threshold keeps being right for p1
        pol.update("p1", {a.key: (1.0 if a.key == low else 0.3) for a in arms})
    assert pol.select("p1")["arm_key"] == low
    assert "personalised from 3" in pol.select("p1")["reason"]
    # another patient: global evidence shrinks towards the same arm, but weaker
    d2 = pol.select("p2")
    assert d2["arm_key"] == low and "across patients" in d2["reason"]
    assert pol.mean(Arm.from_key(low), "p1") > pol.mean(Arm.from_key(low), "p2")
    # persisted
    again = AdaptivePolicy(arms, default, tmp_path / "p.json")
    assert again.select("p1")["arm_key"] == low and len(again.history) == 3


def test_policy_respects_available_models(tmp_path):
    pol = AdaptivePolicy(make_arms(["rf", "cnn"]), Arm("rf", 0.5, 3))
    pol.update("p", {Arm("cnn", 0.4, 3).key: 1.0})
    assert pol.select("p")["arm"]["model"] == "cnn"
    assert pol.select("p", available_models=["rf"])["arm"]["model"] == "rf"


def test_thompson_mode_samples(tmp_path):
    pol = AdaptivePolicy(make_arms(["rf"]), Arm("rf", 0.5, 3), mode="thompson", seed=0)
    picks = {pol.select("p")["arm_key"] for _ in range(30)}
    assert len(picks) > 3       # explores when nothing is known


def test_counterfactual_rewards():
    starts = np.arange(0, 200, 2.0)
    raw = np.zeros(len(starts))
    raw[(starts >= 100) & (starts < 130)] = 0.4          # subtle seizure
    scored = counterfactual_rewards(make_arms(["rf"]), starts, 4.0, np.ones(len(starts), bool),
                                    {"rf": raw}, [(100, 134)], [], True, AnalysisConfig())
    assert scored["rf|0.30|3"]["reward"] == 1.0
    assert scored["rf|0.50|3"]["reward"] == 0.0 and scored["rf|0.50|3"]["fn"] == 1


# ---- end to end ------------------------------------------------------------
@pytest.fixture
def settings(tmp_path):
    s = Settings()
    for attr, name in [("report_dir", "reports"), ("memory_dir", "sessions"), ("model_dir", "models"),
                       ("literature_cache", "lit")]:
        setattr(s, attr, tmp_path / name)
    s.policy_path, s.feedback_path = tmp_path / "policy.json", tmp_path / "fb.jsonl"
    s.literature_sources = ""
    s.monitoring_dir = tmp_path / "monitoring"
    return s


def test_feedback_loop_adapts_for_subtle_patient(settings, rf_model):
    orch = Orchestrator(settings, model=rf_model, memory=LocalJSONMemory(settings.memory_dir))
    rewards, thresholds = [], []
    for k in range(4):
        rec = make_synthetic_recording(duration_sec=400, n_seizures=2, seed=200 + k, seizure_gain=24)
        s = orch.run(rec, patient_id="subtle", narrative=False)
        thresholds.append(s["policy"]["arm"]["threshold"])
        r = orch.apply_feedback(s["session_id"], simulated_feedback(s["findings"]["events"], rec.seizures))
        rewards.append(r["outcome_of_used_setting"]["reward"])
        assert r["arms_evaluated"] == 21          # 7 thresholds x 3 smoothings
    assert thresholds[0] == 0.5                       # starts from defaults
    assert thresholds[-1] < 0.5                       # learned a more sensitive setting
    assert orch.memory.get(s["session_id"])["feedback"][0]["reviewer"] == "simulated-clinician"
    assert "Analysis strategy" in open(s["report_html"]).read()


def test_feedback_api(settings, rf_model, recording):
    api.set_orchestrator(Orchestrator(settings, model=rf_model,
                                      memory=LocalJSONMemory(settings.memory_dir)))
    try:
        c = TestClient(api.app)
        s = api.get_orchestrator().run(recording, patient_id="api-p", narrative=False)
        sid = s["session_id"]
        r = c.post(f"/sessions/{sid}/feedback", json={"verdict": "agree", "reviewer": "dr-x"})
        assert r.status_code == 200, r.text
        assert r.json()["outcome_of_used_setting"]["reward"] == 1.0
        assert c.post(f"/sessions/{sid}/feedback", json={"verdict": "disagree"}).status_code == 422
        assert c.post(f"/sessions/{sid}/feedback",
                      json={"events": [{"index": 1, "label": "nope"}]}).status_code == 422
        assert c.post("/sessions/nope/feedback", json={"verdict": "agree"}).status_code == 404
        pol = c.get("/patients/api-p/policy").json()
        assert pol["next_setting"]["patient_feedback"] == 1 and len(pol["top_settings"]) == 5
    finally:
        api.set_orchestrator(None)


def test_successive_halving(dataset):
    r = successive_halving(dataset, candidates=[("rf", {"n_estimators": 20}), ("svm", {"C": 1.0}),
                                                ("rf", {"n_estimators": 5, "max_depth": 1})],
                           budgets=(0.5, 1.0), eta=2)
    assert r["best"]["name"] in ("rf", "svm") and r["best"]["score"] > 0.9
    assert {row["round"] for row in r["leaderboard"]} == {0, 1}
    assert sum(row["round"] == 1 for row in r["leaderboard"]) == 2     # halved 3 -> 2
    assert r["compute_vs_full_search"] == pytest.approx((3 * 0.5 + 2 * 1.0) / 3, abs=1e-3)
