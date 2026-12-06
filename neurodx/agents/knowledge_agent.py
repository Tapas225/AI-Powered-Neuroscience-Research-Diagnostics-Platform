"""Knowledge Agent: retrieval-augmented literature support.

1. Build a patient context from EEG findings + note analysis.
2. Turn it into a few focused literature queries.
3. Retrieve candidates (PubMed / arXiv / local corpus), de-duplicate.
4. Re-rank by embedding similarity to the patient context.
5. Return evidence items (paper, relevance, matched concepts, key sentence)
   and evidence links: which retrieved papers bear on which finding.

Evidence links are retrieval results for clinician/researcher review, not
conclusions; the LLM-written synthesis is Phase 3.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..knowledge.embeddings import Embedder, TfidfEmbedder
from ..knowledge.sources import LiteratureSource, Paper
from ..nlp.extract import split_sentences
from .base import Agent
from .nlp_agent import NoteAnalysis

_REGION = {"FP": "frontal", "F": "frontal", "T": "temporal", "C": "central", "P": "parietal",
           "O": "occipital"}


def localize(channels: Sequence[str]) -> Dict[str, Optional[str]]:
    """Rough lobe / side from bipolar channel names like 'T7-P7', 'FP2-F8'.
    Channels are assumed ordered by involvement, so earlier ones weigh more."""
    lobes: Counter = Counter()
    sides: Counter = Counter()
    for rank, ch in enumerate(channels):
        w = 1.0 / (rank + 1)
        for el in ch.upper().split("-"):
            m = re.match(r"(FP|F|T|C|P|O)(\d+|Z)", el)
            if not m:
                continue
            lobes[_REGION[m.group(1)]] += w
            n = m.group(2)
            sides["midline" if n == "Z" else ("left" if int(n) % 2 else "right")] += w
    lobe = lobes.most_common(1)[0][0] if lobes else None
    side = sides.most_common(1)[0][0] if sides else None
    if side and sides and sides.most_common(1)[0][1] < 0.6 * sum(sides.values()):
        side = "bilateral"
    return {"lobe": lobe, "side": side}


@dataclass
class Evidence:
    paper: Paper
    relevance: float
    matched_concepts: List[str]
    key_sentence: str
    query: str

    def to_dict(self) -> Dict:
        return {**self.paper.to_dict(), "citation": self.paper.citation(),
                "relevance": round(float(self.relevance), 4),
                "matched_concepts": self.matched_concepts, "key_sentence": self.key_sentence,
                "query": self.query}


@dataclass
class KnowledgeResult:
    status: str                         # ok | no_results | unavailable | skipped
    queries: List[str]
    context: str
    evidence: List[Evidence] = field(default_factory=list)
    links: List[Dict] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    embedder: str = ""

    def to_dict(self) -> Dict:
        return {"status": self.status, "queries": self.queries, "context": self.context,
                "embedder": self.embedder, "evidence": [e.to_dict() for e in self.evidence],
                "links": self.links, "errors": self.errors}


class KnowledgeAgent(Agent):
    name = "knowledge_agent"

    def __init__(self, sources: List[LiteratureSource], embedder: Optional[Embedder] = None,
                 per_query: int = 8, top_k: int = 6, max_queries: int = 5,
                 min_relevance: float = 0.03):
        super().__init__()
        self.sources = sources
        self.embedder = embedder or TfidfEmbedder()
        self.per_query, self.top_k, self.max_queries = per_query, top_k, max_queries
        self.min_relevance = min_relevance

    # ---- context & queries ----------------------------------------------
    @staticmethod
    def concepts(eeg: Optional[Dict], notes: Optional[NoteAnalysis]) -> Dict[str, List[str]]:
        c: Dict[str, List[str]] = {"symptom": [], "history": [], "medication": [], "eeg": []}
        if notes:
            for cat in c:
                c[cat] = notes.concepts(cat)
        if eeg and eeg.get("seizure_detected"):
            loc = localize([ch for e in eeg.get("events", [])[:1] for ch in e.get("top_channels", [])])
            if loc["lobe"]:
                c["eeg"].insert(0, f"{loc['lobe']} lobe ictal activity")
        return c

    @staticmethod
    def build_context(eeg: Optional[Dict], notes: Optional[NoteAnalysis],
                      concepts: Dict[str, List[str]]) -> str:
        parts = []
        if eeg:
            parts.append(eeg.get("impression", ""))
        if notes:
            parts.append(notes.summary)
        for cat, vals in concepts.items():
            if vals:
                parts.append(f"{cat}: {', '.join(vals)}")
        return " ".join(p for p in parts if p).strip()

    def build_queries(self, eeg: Optional[Dict], concepts: Dict[str, List[str]]) -> List[str]:
        q: List[str] = []
        sym = [s for s in concepts["symptom"] if s not in ("seizure",)]
        hist = concepts["history"]
        # 1. EEG detection finding
        if eeg and eeg.get("seizure_detected"):
            loc = localize([ch for e in eeg.get("events", [])[:1] for ch in e.get("top_channels", [])])
            if loc["lobe"]:
                q.append(f'"{loc["lobe"]} lobe epilepsy" AND EEG')
        # 2. clinical picture: structural/aetiological history first, then semiology
        if hist:
            q.append(f'"{hist[0]}" AND (seizure OR epilepsy)')
        if sym:
            q.append(" AND ".join(f'"{s}"' for s in sym[:2]) + " AND epilepsy")
        # 3. treatment
        for med in concepts["medication"][:1]:
            target = sym[0] if sym else "epilepsy"
            q.append(f'"{med}" AND "{target}"')
        # 4. methods context for the automated detection itself
        if eeg and eeg.get("seizure_detected"):
            q.append('"seizure detection" AND EEG AND "machine learning"')
        if not q:
            q.append('"epileptic seizure" AND EEG')
        return list(dict.fromkeys(q))[: self.max_queries]

    # ---- retrieval & ranking ---------------------------------------------
    def retrieve(self, queries: List[str]):
        papers: Dict[str, Paper] = {}
        origin: Dict[str, str] = {}
        errors: List[str] = []
        for src in self.sources:
            for query in queries:
                try:
                    found = src.search(query, self.per_query)
                except Exception as exc:  # network down, quota, parse error
                    errors.append(f"{src.name}: {type(exc).__name__}: {exc}")
                    self.log.warning("%s search failed for %r: %s", src.name, query, exc)
                    break  # don't hammer a source that is failing
                for p in found:
                    key = p.id or p.title.lower()
                    if key not in papers and p.title.lower() not in {x.title.lower() for x in papers.values()}:
                        papers[key] = p
                        origin[key] = query
        return list(papers.values()), [origin[p.id or p.title.lower()] for p in papers.values()], errors

    def _key_sentence(self, paper: Paper, q: np.ndarray) -> str:
        sents = [s.strip() for _, s in split_sentences(paper.abstract) if len(s.split()) > 5]
        if not sents:
            return ""
        sims = self.embedder.embed(sents) @ q.ravel()
        return sents[int(np.argmax(sims))][:400]

    @staticmethod
    def _matched(paper: Paper, concepts: Dict[str, List[str]]) -> List[str]:
        text = paper.text.lower()
        out = []
        for vals in concepts.values():
            for v in vals:
                head = v.lower().replace(" lobe ictal activity", " lobe")
                if head and head in text:
                    out.append(v)
        return list(dict.fromkeys(out))

    def run(self, eeg: Optional[Dict] = None, notes: Optional[NoteAnalysis] = None) -> KnowledgeResult:
        concepts = self.concepts(eeg, notes)
        context = self.build_context(eeg, notes, concepts)
        queries = self.build_queries(eeg, concepts)
        if not self.sources:
            return KnowledgeResult("skipped", queries, context, embedder=self.embedder.name)
        papers, origins, errors = self.retrieve(queries)
        if not papers:
            status = "unavailable" if errors else "no_results"
            return KnowledgeResult(status, queries, context, errors=errors, embedder=self.embedder.name)

        self.embedder.fit([p.text for p in papers] + [context])
        doc_vecs = self.embedder.embed([p.text for p in papers])
        q = self.embedder.embed([context])[0]
        sims = doc_vecs @ q
        order = [i for i in np.argsort(sims)[::-1][: self.top_k] if sims[i] >= self.min_relevance]
        if not order:
            return KnowledgeResult("no_results", queries, context, errors=errors,
                                   embedder=self.embedder.name)
        evidence = [Evidence(papers[i], float(sims[i]), self._matched(papers[i], concepts),
                             self._key_sentence(papers[i], q), origins[i]) for i in order]

        links = []
        for cat, vals in concepts.items():
            for v in vals:
                refs = [e.paper.id for e in evidence if v in e.matched_concepts]
                if refs:
                    links.append({"finding": v, "category": cat, "papers": refs})
        return KnowledgeResult("ok", queries, context, evidence, links, errors, self.embedder.name)
