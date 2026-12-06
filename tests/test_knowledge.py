"""Knowledge agent tests. All papers below are FICTIONAL fixtures."""
import json

import pytest

from neurodx.agents.knowledge_agent import KnowledgeAgent, localize
from neurodx.agents.nlp_agent import NLPAgent
from neurodx.knowledge.sources import (ArxivSource, CachedHttp, LocalCorpusSource, Paper,
                                       PubMedSource)

EFETCH = b"""<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
  <Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
   <ISOAbbreviation>Test J Neurol</ISOAbbreviation></Journal>
  <ArticleTitle>Fixture study of temporal lobe epilepsy and <i>mesial temporal sclerosis</i></ArticleTitle>
  <Abstract><AbstractText Label="BACKGROUND">Temporal lobe epilepsy is often associated with mesial temporal sclerosis.</AbstractText>
   <AbstractText Label="RESULTS">Patients with aura and focal seizure semiology responded to levetiracetam in this fictional cohort.</AbstractText></Abstract>
  <AuthorList><Author><LastName>Fixture</LastName><ForeName>Ada</ForeName></Author>
   <Author><LastName>Example</LastName><ForeName>Bo</ForeName></Author></AuthorList>
 </Article></MedlineCitation></PubmedArticle>
 <PubmedArticle><MedlineCitation><PMID>222</PMID><Article>
  <Journal><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue>
   <Title>Journal of Placeholder Cardiology</Title></Journal>
  <ArticleTitle>Fixture paper on cardiac arrhythmia monitoring</ArticleTitle>
  <Abstract><AbstractText>Heart rhythm devices were evaluated in a placeholder population of adults.</AbstractText></Abstract>
 </Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.00001v1</id><published>2024-01-02T00:00:00Z</published>
<title>Fixture deep learning seizure detection
 from scalp EEG</title><summary>A fictional CNN detects seizures in EEG recordings with high sensitivity.</summary>
<author><name>Test Author</name></author></entry></feed>"""


class FakeHttp:
    def __init__(self):
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, params))
        if "esearch" in url:
            return json.dumps({"esearchresult": {"idlist": ["111", "222"]}}).encode()
        if "efetch" in url:
            return EFETCH
        if "arxiv" in url:
            return ATOM
        raise AssertionError(url)


def test_pubmed_parse_and_params():
    http = FakeHttp()
    papers = PubMedSource(http, email="a@b.c", min_interval=0).search('"x" AND y', 5)
    assert [p.id for p in papers] == ["PMID:111", "PMID:222"]
    p = papers[0]
    assert p.title.endswith("mesial temporal sclerosis")              # inline markup kept as text
    assert p.abstract.startswith("BACKGROUND: Temporal lobe epilepsy")
    assert p.year == 2024 and p.journal == "Test J Neurol" and p.authors[0] == "Ada Fixture"
    assert papers[1].year == 2019
    assert p.citation().startswith("Fixture et al. (2024).")
    assert http.calls[0][1]["email"] == "a@b.c" and http.calls[0][1]["tool"] == "neurodx"


def test_arxiv_parse():
    [p] = ArxivSource(FakeHttp()).search("seizure AND EEG")
    assert p.id == "arXiv:2401.00001v1" and p.title == "Fixture deep learning seizure detection from scalp EEG"


def test_cached_http(tmp_path):
    http = FakeHttp()
    cached = CachedHttp(http, tmp_path)
    a = cached("https://eutils/efetch", {"id": "1"})
    b = cached("https://eutils/efetch", {"id": "1"})
    assert a == b and len(http.calls) == 1


@pytest.mark.parametrize("chans,lobe,side", [
    (["T7-P7", "F7-T7", "FP1-F7"], "temporal", "left"),
    (["P4-O2", "C4-P4"], "parietal", "right"),
    (["FZ-CZ", "CZ-PZ"], "central", "midline"),
])
def test_localize(chans, lobe, side):
    assert localize(chans) == {"lobe": lobe, "side": side}


NOTE = ("32-year-old male with aura and focal seizures. MRI shows mesial temporal sclerosis. "
        "On levetiracetam.")
EEG = {"seizure_detected": True, "seizure_probability": 0.97,
       "impression": "1 seizure-like event detected.",
       "events": [{"top_channels": ["T7-P7", "F7-T7", "T8-P8"]}]}


def test_knowledge_agent_ranks_relevant_first():
    agent = KnowledgeAgent([PubMedSource(FakeHttp(), min_interval=0), ArxivSource(FakeHttp())])
    notes = NLPAgent().run(NOTE)
    r = agent.run(EEG, notes)
    assert r.status == "ok"
    assert '"temporal lobe epilepsy" AND EEG' in r.queries
    assert any("levetiracetam" in q for q in r.queries)
    ids = [e.paper.id for e in r.evidence]
    assert ids[0] == "PMID:111" and "PMID:222" not in ids           # off-topic paper filtered
    top = r.evidence[0]
    assert {"mesial temporal sclerosis", "levetiracetam", "temporal lobe ictal activity"} <= set(top.matched_concepts)
    assert "mesial temporal sclerosis" in top.key_sentence.lower() or "levetiracetam" in top.key_sentence
    assert {"finding": "levetiracetam", "category": "medication", "papers": ["PMID:111"]} in r.links
    assert len(set(ids)) == len(ids) == 2


def test_knowledge_agent_unavailable_when_sources_fail():
    def down(url, params):
        raise OSError("network down")
    r = KnowledgeAgent([PubMedSource(down, min_interval=0)]).run(EEG, None)
    assert r.status == "unavailable" and "network down" in r.errors[0]
    assert r.queries  # queries still reported for transparency


def test_knowledge_agent_without_notes_or_sources():
    r = KnowledgeAgent([]).run({"seizure_detected": False, "seizure_probability": 0.1,
                                "impression": "none", "events": []}, None)
    assert r.status == "skipped" and r.queries == ['"epileptic seizure" AND EEG']


def test_local_corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(Paper(f"DOC:{i}", t, a).to_dict()) for i, (t, a) in enumerate([
        ("Fixture note on gardening", "Tomatoes need sun."),
        ("Fixture review of focal seizures", "Focal seizures with aura and mesial temporal sclerosis."),
    ])))
    r = KnowledgeAgent([LocalCorpusSource(path)]).run(None, NLPAgent().run(NOTE))
    assert r.evidence[0].paper.id == "DOC:1"
