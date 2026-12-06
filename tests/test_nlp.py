import pytest

from neurodx.agents.nlp_agent import NLPAgent
from neurodx.nlp.extract import extract_attributes, extract_entities, split_sentences

NOTE = """HPI: 24-year-old female with a history of febrile seizures in childhood presents after a
witnessed generalized tonic-clonic seizure lasting 2 minutes. She reports an aura of deja vu
beforehand and bit her tongue. Postictal confusion for 20 minutes. Denies headache or fever.
No history of head trauma. Reports sleep deprivation this week.
Currently on levetiracetam 500 mg BID; lamotrigine was discontinued due to rash.
Family history of epilepsy (mother). Has 2 focal seizures per month.
Prior EEG: left temporal sharp waves, possible focal slowing. MRI suspicious for mesial temporal sclerosis."""


@pytest.fixture(scope="module")
def analysis():
    return NLPAgent().run(NOTE).to_dict()


def test_symptoms_meds_history(analysis):
    assert {"generalized tonic-clonic seizure", "aura", "tongue biting",
            "postictal confusion", "focal seizure"} <= set(analysis["symptoms"])
    assert analysis["medications"] == ["levetiracetam"]          # lamotrigine discontinued
    assert "febrile seizures" in analysis["history"]
    assert {"sharp waves", "focal slowing"} <= set(analysis["eeg_findings"])


def test_negation_uncertainty_family(analysis):
    assert {"headache", "fever", "traumatic brain injury", "lamotrigine"} <= set(analysis["negated"])
    assert "headache" not in analysis["symptoms"]
    assert {"focal slowing", "mesial temporal sclerosis"} <= set(analysis["uncertain"])
    assert "sharp waves" not in analysis["uncertain"]             # cue scoped to its own clause
    assert analysis["family_history"] == ["family history of epilepsy"]
    assert "epilepsy" not in analysis["history"]


def test_attributes(analysis):
    a = analysis["attributes"]
    assert a["age"] == 24 and a["sex"] == "female"
    assert a["seizure_frequency"][0]["count"] == 2 and a["seizure_frequency"][0]["per"] == "month"
    assert {d["value"] for d in a["durations"]} == {2.0, 20.0}


def test_summary_starts_with_presenting_problem(analysis):
    assert analysis["summary"].startswith("HPI: 24-year-old female")
    assert "\n" not in analysis["summary"]


def test_hard_wraps_do_not_split_sentences():
    sents = [s for _, s in split_sentences("A patient had a\nseizure today. Next one.\nPlan: rest.")]
    assert sents == ["A patient had a seizure today.", "Next one.", "Plan: rest."]


@pytest.mark.parametrize("text,concept,negated", [
    ("Patient denies seizures.", "seizure", True),
    ("No seizures but has headaches.", "headache", False),
    ("Seizures were ruled out.", "seizure", True),
    ("Patient is fit and well.", None, None),                  # 'fit' is not a seizure
    ("Absence of fever.", "fever", True),
])
def test_negation_cases(text, concept, negated):
    ents = extract_entities(text)
    if concept is None:
        assert not ents
    else:
        [e] = [x for x in ents if x.concept == concept]
        assert e.negated is negated


def test_longest_match_wins():
    ents = extract_entities("History of febrile seizures.")
    assert [e.concept for e in ents] == ["febrile seizures"]


def test_age_sex_variants():
    assert extract_attributes("7-year-old boy with staring spells")["sex"] == "male"
    assert extract_attributes("62 yo F presents")["age"] == 62


def test_empty_note():
    r = NLPAgent().run("   ")
    assert r.entities == [] and r.warnings == ["empty note"]


def test_transformer_backend_falls_back(monkeypatch):
    agent = NLPAgent(backend="transformer", ner_model="this/does-not-exist")
    monkeypatch.setitem(__import__("sys").modules, "transformers", None)  # simulate not installed
    r = agent.run("Patient had a seizure.")
    assert r.backend == "lexicon" and r.warnings and "unavailable" in r.warnings[0]
    assert r.concepts("symptom") == ["seizure"]
