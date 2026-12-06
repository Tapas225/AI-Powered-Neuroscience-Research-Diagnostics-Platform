"""NLP Agent: clinical notes -> structured findings + summary.

Backends
  lexicon      (default) offline extractor + extractive summary
  transformer  HuggingFace token-classification model (biomedical NER) on top
               of the lexicon; needs `pip install transformers` and internet
               access to download the model the first time. Falls back to the
               lexicon if unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..nlp.extract import Entity, extract_attributes, extract_entities
from ..nlp.summarize import extractive_summary
from .base import Agent

DEFAULT_NER_MODEL = "d4data/biomedical-ner-all"
# map biomedical NER labels onto our categories
_HF_LABELS = {"sign_symptom": "symptom", "disease_disorder": "history", "medication": "medication",
              "diagnostic_procedure": "eeg"}


@dataclass
class NoteAnalysis:
    entities: List[Entity]
    attributes: Dict
    summary: str
    backend: str
    warnings: List[str] = field(default_factory=list)

    def concepts(self, category: Optional[str] = None, asserted: bool = True) -> List[str]:
        seen: Dict[str, None] = {}
        for e in self.entities:
            if (category is None or e.category == category) and (e.asserted or not asserted):
                seen.setdefault(e.concept, None)
        return list(seen)

    def negated(self) -> List[str]:
        return list(dict.fromkeys(e.concept for e in self.entities if e.negated))

    def to_dict(self) -> Dict:
        return {
            "backend": self.backend,
            "summary": self.summary,
            "symptoms": self.concepts("symptom"),
            "medications": self.concepts("medication"),
            "history": self.concepts("history"),
            "eeg_findings": self.concepts("eeg"),
            "negated": self.negated(),
            "uncertain": list(dict.fromkeys(e.concept for e in self.entities
                                            if e.uncertain and e.asserted)),
            "family_history": list(dict.fromkeys(e.concept for e in self.entities if e.family)),
            "attributes": self.attributes,
            "entities": [e.to_dict() for e in self.entities],
            "warnings": self.warnings,
        }


class NLPAgent(Agent):
    name = "nlp_agent"

    def __init__(self, backend: str = "lexicon", ner_model: str = DEFAULT_NER_MODEL,
                 summary_sentences: int = 3):
        super().__init__()
        self.backend = backend
        self.ner_model = ner_model
        self.k = summary_sentences
        self._pipe = None
        self._pipe_error: Optional[str] = None

    def _hf_pipeline(self):
        if self._pipe is None and self._pipe_error is None:
            try:
                from transformers import pipeline
                self._pipe = pipeline("token-classification", model=self.ner_model,
                                      aggregation_strategy="simple")
            except Exception as exc:  # missing package, no network, bad model id
                self._pipe_error = f"transformer backend unavailable ({type(exc).__name__}: {exc}); used lexicon"
                self.log.warning(self._pipe_error)
        return self._pipe

    def _transformer_entities(self, text: str, existing: List[Entity]) -> List[Entity]:
        pipe = self._hf_pipeline()
        if pipe is None:
            return []
        from ..nlp.extract import _context, split_sentences

        sents = split_sentences(text)
        out = []
        for ent in pipe(text):
            cat = _HF_LABELS.get(str(ent.get("entity_group", "")).lower())
            if not cat:
                continue
            a, b = int(ent["start"]), int(ent["end"])
            if any(not (b <= e.start or a >= e.end) for e in existing):
                continue  # lexicon already covers this span
            s_idx = max(i for i, (off, _) in enumerate(sents) if off <= a) if sents else 0
            off, sent = sents[s_idx]
            neg, unc, fam = _context(sent, a - off, b - off)
            out.append(Entity(text[a:b].lower(), cat, text[a:b], s_idx, a, b, neg, unc, fam,
                              source="transformer"))
        return out

    def run(self, text: str) -> NoteAnalysis:
        text = (text or "").strip()
        warnings: List[str] = []
        if not text:
            return NoteAnalysis([], {}, "", self.backend, ["empty note"])
        entities = extract_entities(text)
        backend = "lexicon"
        if self.backend == "transformer":
            extra = self._transformer_entities(text, entities)
            if self._pipe_error:
                warnings.append(self._pipe_error)
            else:
                backend = f"lexicon+{self.ner_model}"
                entities = sorted(entities + extra, key=lambda e: e.start)
        return NoteAnalysis(entities, extract_attributes(text),
                            extractive_summary(text, entities, self.k), backend, warnings)
