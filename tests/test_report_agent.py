import json

import pytest

from neurodx.agents.report_agent import ReportGeneratorAgent, build_fact_sheet
from neurodx.llm import create_llm

EEG = {"model": "rf", "impression": "1 seizure-like event(s) detected (high confidence, peak P=0.97).",
       "seizure_detected": True, "seizure_probability": 0.97, "confidence": "high", "n_events": 1,
       "threshold": 0.5, "windows_analysed": 299, "windows_rejected_quality": 0,
       "recording_duration_sec": 600.0, "missing_channels": [],
       "events": [{"onset_sec": 126.0, "offset_sec": 166.0, "duration_sec": 40.0,
                   "peak_probability": 0.97, "mean_probability": 0.91,
                   "top_channels": ["T7-P7", "F7-T7", "P7-O1"]}],
       "model_validation": {"auroc": 0.95, "sensitivity": 0.8, "specificity": 0.97, "f1": 0.81}}
NOTES = {"summary": "24-year-old female with aura.", "symptoms": ["aura"], "history": [],
         "medications": ["levetiracetam"], "eeg_findings": [], "negated": ["fever"],
         "uncertain": [], "family_history": [], "attributes": {"age": 24, "sex": "female"}}
LIT = {"status": "ok", "evidence": [
    {"id": "PMID:111", "citation": "Fixture et al. (2024). Fixture TLE study. Test J.",
     "key_sentence": "Fixture sentence.", "abstract": "Fixture abstract.", "matched_concepts": ["aura"]}]}

GOOD = {
    "clinical_summary": "24-year-old female; EEG shows one event with peak probability 0.97 [1].",
    "eeg_findings": "Event at 126.0 s over left temporal channels, consistent with focal onset.",
    "clinical_correlation": "Aura is consistent with temporal involvement [1]. Fever was denied.",
    "literature_context": "A fixture study links aura with temporal lobe epilepsy [1, 3].",
    "considerations": ["Review flagged segments [7].", "Consider video-EEG."],
    "limitations": "Screening model; AUROC 0.95 on held-out patients.",
    "abstract": {"background": "b", "methods": "m", "results": "Detector flagged 1 event, P 0.42.",
                 "conclusions": "The patient has epilepsy."},
}


class FakeLLM:
    name, model = "fake", "fake-1"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def generate(self, system, prompt, max_tokens=2000, temperature=0.2):
        self.calls.append((system, prompt))
        return self.reply


def test_llm_output_is_validated():
    llm = FakeLLM("Sure, here it is:\n" + json.dumps(GOOD) + "\nThanks")
    r = ReportGeneratorAgent(llm).run(EEG, NOTES, LIT, {"lobe": "temporal", "side": "left"})
    assert r.writer == "fake:fake-1"
    # valid citation kept, invalid ones removed
    assert r.sections["clinical_summary"].endswith("[1].")
    assert r.sections["literature_context"].endswith("[1].")
    assert r.sections["considerations"][0] == "Review flagged segments."
    w = " | ".join(r.warnings)
    assert "non-existent evidence [3]" in w and "non-existent evidence [7]" in w
    assert "number 0.42 not found" in w                       # hallucinated number flagged
    assert "0.97" not in w and "126.0" not in w and "0.95" not in w   # grounded numbers pass
    assert "abstract.conclusions: definitive diagnostic language" in w
    assert r.references == [{"n": 1, "id": "PMID:111", "citation": LIT["evidence"][0]["citation"]}]
    # the prompt is grounded in the fact sheet
    system, prompt = llm.calls[0]
    assert "Use ONLY facts" in system and '"PMID:111"' in prompt and '"temporal"' in prompt


def test_bad_llm_output_falls_back_to_template():
    r = ReportGeneratorAgent(FakeLLM("I cannot do that.")).run(EEG, NOTES, LIT)
    assert r.writer == "template" and "no JSON" in r.warnings[0]
    assert "24-year-old female" in r.sections["clinical_summary"]


def test_template_without_notes_or_literature():
    r = ReportGeneratorAgent(None).run(EEG)
    assert r.writer == "template" and r.warnings == []
    assert r.sections["clinical_correlation"] == "No clinical notes were provided."
    assert "No literature" in r.sections["literature_context"]
    assert "auroc 0.95" in r.sections["limitations"]


def test_fact_sheet_only_includes_ok_literature():
    assert build_fact_sheet(EEG, None, {"status": "unavailable", "evidence": []})["evidence"] == []


def test_create_llm():
    assert create_llm("template") is None
    with pytest.raises(ValueError, match="NEURODX_BEDROCK_MODEL_ID"):
        create_llm("bedrock", "")
    with pytest.raises(ValueError):
        create_llm("gpt")
