"""Report Generator Agent (Phase 3).

Writes a clinician-friendly narrative and a research-style abstract from the
structured outputs of the other agents. The LLM only sees a JSON "fact sheet"
plus numbered literature evidence and must cite evidence as [n]. Output is
then checked:
  - citations must point at evidence that exists (invalid ones are removed)
  - decimal numbers must appear in the fact sheet (otherwise flagged)
  - definitive-diagnosis language is flagged
If no LLM is configured or the call fails, a deterministic template writer is
used so the pipeline always produces a report.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..llm import LLMClient
from .base import Agent

SECTIONS = ["clinical_summary", "eeg_findings", "clinical_correlation", "literature_context",
            "considerations", "limitations"]
ABSTRACT = ["background", "methods", "results", "conclusions"]

SYSTEM = """You are a clinical neurophysiology report assistant inside a research prototype.
You write for neurologists. You receive a JSON fact sheet produced by automated agents
(EEG seizure detector, clinical-note extractor, literature retrieval).

Rules:
- Use ONLY facts in the fact sheet. Do not invent patient details, numbers, drugs or findings.
- Cite literature only as [n] using the evidence numbers given; never cite anything else.
  If no evidence is given, do not cite.
- The detector output is a screening signal, not a diagnosis. Never state a definitive
  diagnosis; use wording such as "consistent with", "suggests", "warrants review".
- Distinguish negated and uncertain note findings from asserted ones.
- Be concise and specific. Plain clinical English, no markdown headings.
Return ONLY a JSON object with exactly these keys:
{"clinical_summary": str, "eeg_findings": str, "clinical_correlation": str,
 "literature_context": str, "considerations": [str, ...], "limitations": str,
 "abstract": {"background": str, "methods": str, "results": str, "conclusions": str}}"""

_DIAGNOSIS = re.compile(r"\b(?:is diagnosed with|diagnosis of \w+ is confirmed|confirms? (?:the|a) "
                        r"diagnosis|definitive(?:ly)? diagnos\w*|has epilepsy)\b", re.I)
_CITE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")
_DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d+)(?!\w|\.\d)")


@dataclass
class NarrativeReport:
    sections: Dict[str, object]
    abstract: Dict[str, str]
    writer: str                         # "anthropic:<model>" | "bedrock:<id>" | "template"
    warnings: List[str] = field(default_factory=list)
    references: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"writer": self.writer, "sections": self.sections, "abstract": self.abstract,
                "warnings": self.warnings, "references": self.references}


def build_fact_sheet(eeg: Dict, notes: Optional[Dict], literature: Optional[Dict],
                     localization: Optional[Dict] = None) -> Dict:
    facts: Dict = {
        "eeg": {k: eeg.get(k) for k in ("impression", "seizure_detected", "seizure_probability",
                                        "confidence", "n_events", "threshold",
                                        "windows_analysed", "windows_rejected_quality",
                                        "recording_duration_sec", "missing_channels")},
        "events": eeg.get("events", []),
        "model": {"name": eeg.get("model"),
                  "held_out_validation": {k: round(v, 3) for k, v in
                                          (eeg.get("model_validation") or {}).items()
                                          if k in ("accuracy", "precision", "sensitivity",
                                                    "specificity", "f1", "auroc")}},
    }
    if localization:
        facts["eeg"]["approximate_localization"] = localization
    if notes:
        facts["clinical_notes"] = {k: notes.get(k) for k in (
            "summary", "symptoms", "history", "medications", "eeg_findings", "negated",
            "uncertain", "family_history", "attributes")}
    evidence = []
    if literature and literature.get("status") == "ok":
        for i, ev in enumerate(literature.get("evidence", []), 1):
            evidence.append({"n": i, "citation": ev["citation"], "id": ev["id"],
                             "key_sentence": ev.get("key_sentence", ""),
                             "abstract": (ev.get("abstract") or "")[:700],
                             "matched_findings": ev.get("matched_concepts", [])})
    facts["evidence"] = evidence
    return facts


class ReportGeneratorAgent(Agent):
    name = "report_agent"

    def __init__(self, llm: Optional[LLMClient] = None, max_tokens: int = 2500):
        super().__init__()
        self.llm = llm
        self.max_tokens = max_tokens

    # ---- LLM path ---------------------------------------------------------
    @staticmethod
    def build_prompt(facts: Dict) -> str:
        return ("Fact sheet:\n```json\n" + json.dumps(facts, indent=1, default=float) +
                "\n```\nWrite the report JSON now.")

    @staticmethod
    def parse(text: str) -> Dict:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("LLM response contained no JSON object")
        data = json.loads(m.group(0))
        missing = [k for k in SECTIONS + ["abstract"] if k not in data]
        if missing:
            raise ValueError(f"LLM response missing keys: {missing}")
        return data

    @staticmethod
    def validate(data: Dict, facts: Dict) -> List[str]:
        """Mutates `data` in place (removes bad citations); returns warnings."""
        warnings: List[str] = []
        n_ev = len(facts.get("evidence", []))
        fact_numbers = set(_DECIMAL.findall(json.dumps(facts, default=float)))
        fact_numbers |= {f"{float(x):.2f}" for x in fact_numbers} | {f"{float(x):.1f}" for x in fact_numbers}

        def check(text: str, where: str) -> str:
            def fix(m):
                nums = []
                for part in re.split(r"\s*,\s*", m.group(1)):
                    if re.search(r"[–-]", part):
                        a, b = [int(x) for x in re.split(r"\s*[–-]\s*", part)]
                        nums += list(range(a, b + 1))
                    else:
                        nums.append(int(part))
                good = [n for n in nums if 1 <= n <= n_ev]
                bad = [n for n in nums if n not in good]
                if bad:
                    warnings.append(f"{where}: removed citation(s) to non-existent evidence {bad}")
                return "[" + ", ".join(map(str, good)) + "]" if good else ""
            text = _CITE.sub(fix, text)
            for num in _DECIMAL.findall(text):
                if num not in fact_numbers and f"{float(num):.2f}" not in fact_numbers:
                    warnings.append(f"{where}: number {num} not found in the fact sheet")
            if _DIAGNOSIS.search(text):
                warnings.append(f"{where}: definitive diagnostic language")
            return re.sub(r"\s+([.,;])", r"\1", text).strip()

        for k in SECTIONS:
            v = data.get(k)
            if isinstance(v, list):
                data[k] = [check(str(x), k) for x in v]
            else:
                data[k] = check(str(v or ""), k)
        data["abstract"] = {k: check(str((data.get("abstract") or {}).get(k, "")), f"abstract.{k}")
                            for k in ABSTRACT}
        return warnings

    # ---- template path ----------------------------------------------------
    @staticmethod
    def template(facts: Dict) -> Dict:
        eeg, notes, ev = facts["eeg"], facts.get("clinical_notes") or {}, facts["evidence"]
        attrs = notes.get("attributes") or {}
        who = " ".join(str(x) for x in (f"{attrs['age']}-year-old" if "age" in attrs else "",
                                        attrs.get("sex", "")) if x) or "Patient"
        loc = eeg.get("approximate_localization") or {}
        where = " ".join(x for x in (loc.get("side"), loc.get("lobe")) if x and x != "bilateral")
        sym = ", ".join(notes.get("symptoms") or []) or "none recorded"
        hist = ", ".join(notes.get("history") or []) or "none recorded"
        meds = ", ".join(notes.get("medications") or []) or "none recorded"
        detected = eeg.get("seizure_detected")
        summary = (f"{who}. Automated EEG analysis: {eeg.get('impression')}"
                   + (f" Notes report: {sym}." if notes else ""))
        findings = eeg.get("impression", "")
        if detected and where:
            findings += f" Activity is most prominent over {where} channels."
        corr = (f"Reported symptoms: {sym}. History: {hist}. Current medications: {meds}."
                if notes else "No clinical notes were provided.")
        if notes.get("negated"):
            corr += f" Explicitly negated or not current: {', '.join(notes['negated'])}."
        lit = ("; ".join(f"[{e['n']}] {e['citation']}" for e in ev[:4]) if ev
               else "No literature evidence was retrieved.")
        considerations = ["Review the flagged EEG segments visually before any clinical use."]
        if detected:
            considerations.append("Correlate detected events with clinical semiology and video, if available.")
        if notes.get("uncertain"):
            considerations.append(f"Clarify uncertain findings: {', '.join(notes['uncertain'])}.")
        hv = facts["model"]["held_out_validation"]
        hv_txt = ", ".join(f"{k} {v:.2f}" for k, v in hv.items()) or "n/a"
        limitations = ("Generated without an LLM (template writer). Detection model performance "
                       f"on held-out patients: {hv_txt}. Not clinically validated.")
        abstract = {
            "background": "Automated screening of scalp EEG for seizure activity, combined with "
                          "clinical-note extraction and literature retrieval.",
            "methods": f"Recording analysed with the {facts['model']['name']} detector over "
                       f"{eeg.get('windows_analysed')} windows; notes processed by a rule-based "
                       "extractor; literature ranked by semantic similarity.",
            "results": findings,
            "conclusions": "Findings are a screening signal for expert review, not a diagnosis.",
        }
        return {"clinical_summary": summary, "eeg_findings": findings,
                "clinical_correlation": corr, "literature_context": lit,
                "considerations": considerations, "limitations": limitations, "abstract": abstract}

    # ---- entry point ------------------------------------------------------
    def run(self, eeg: Dict, notes: Optional[Dict] = None, literature: Optional[Dict] = None,
            localization: Optional[Dict] = None) -> NarrativeReport:
        facts = build_fact_sheet(eeg, notes, literature, localization)
        refs = [{"n": e["n"], "id": e["id"], "citation": e["citation"]} for e in facts["evidence"]]
        warnings: List[str] = []
        if self.llm is not None:
            try:
                raw = self.llm.generate(SYSTEM, self.build_prompt(facts), self.max_tokens)
                data = self.parse(raw)
                warnings = self.validate(data, facts)
                return NarrativeReport({k: data[k] for k in SECTIONS}, data["abstract"],
                                       f"{self.llm.name}:{self.llm.model}", warnings, refs)
            except Exception as exc:
                warnings.append(f"LLM writer failed ({type(exc).__name__}: {exc}); used template")
                self.log.warning(warnings[-1])
        data = self.template(facts)
        return NarrativeReport({k: data[k] for k in SECTIONS}, data["abstract"], "template",
                               warnings, refs)
