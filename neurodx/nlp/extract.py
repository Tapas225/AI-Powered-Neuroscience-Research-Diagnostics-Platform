"""Offline clinical-note information extraction.

Lexicon matching (longest span wins) + NegEx-style negation, uncertainty and
family-history context, plus regexes for demographics, seizure frequency and
duration. Deterministic, fast, needs no model download — the baseline that
the transformer backend is compared against.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from .lexicon import CATEGORIES, FAMILY, NEG_POST, NEG_PRE, SCOPE_BREAK, UNCERTAIN


@dataclass
class Entity:
    concept: str
    category: str            # symptom | medication | history | eeg
    text: str
    sentence: int
    start: int
    end: int
    negated: bool = False
    uncertain: bool = False
    family: bool = False
    source: str = "lexicon"

    @property
    def asserted(self) -> bool:
        return not (self.negated or self.family)

    def to_dict(self) -> Dict:
        return asdict(self)


def _alt(patterns: List[str]) -> str:
    return "(?:" + "|".join(patterns) + ")"


_COMPILED: List[Tuple[str, str, re.Pattern]] = [
    (cat, concept, re.compile(r"(?<![\w-])" + _alt(forms) + r"(?![\w])", re.I))
    for cat, table in CATEGORIES.items() for concept, forms in table.items()
]
_NEG_PRE = re.compile(r"\b" + _alt(NEG_PRE) + r"\b", re.I)
_NEG_POST = re.compile(r"\b" + _alt(NEG_POST) + r"\b", re.I)
_BREAK = re.compile(r"(?:\b(?:but|however|although|except|which|apart from)\b|;)", re.I)
_UNCERTAIN = re.compile(r"(?:\b" + _alt([u for u in UNCERTAIN if u not in (r"\?",)]) + r"\b|\?)", re.I)
_FAMILY = re.compile(_alt(FAMILY), re.I)
# sentence ends, blank lines, or a new "Header:" line; single hard-wraps are not breaks
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n\s*\n+|\n(?=\s*[A-Z][A-Za-z /]{1,25}:)")

_NUM = r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|several|multiple|few)"
_FREQ = re.compile(_NUM + r"\s+(?:\w+\s+){0,2}?(?:seizures?|episodes?|events?|spells)\s+"
                   r"(?:per|a|each|every|/)\s*(day|week|month|year)", re.I)
_DUR = re.compile(r"(?:lasting|lasted|duration of|for)\s+(?:about\s+|approximately\s+|~)?"
                  + _NUM + r"\s*(?:-\s*\d+\s*)?(sec(?:ond)?s?|min(?:ute)?s?|hours?)", re.I)
_AGE_SEX = re.compile(r"(\d{1,3})[- ](?:year|yr|y)[- ]?(?:old|o)?\s*(?:-\s*)?"
                      r"(male|female|man|woman|boy|girl|m|f)\b", re.I)


def split_sentences(text: str) -> List[Tuple[int, str]]:
    """Return (char_offset, sentence) pairs."""
    out, pos = [], 0
    for part in _SENT.split(text):
        idx = text.find(part, pos)
        if part.strip():
            out.append((idx, part.replace("\n", " ")))
        pos = idx + len(part)
    return out


def _tokens(s: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", s)


def _context(sentence: str, start: int, end: int) -> Tuple[bool, bool, bool]:
    before = sentence[:start]
    # restrict pre-context to the current clause, last 6 tokens
    parts = _BREAK.split(before)
    clause = parts[-1] if parts else before
    pre = " ".join(_tokens(clause)[-6:])
    after_clause = re.split(r"[,;]|\b(?:but|however|although|and)\b", sentence[end:])[0]
    post = " ".join(_tokens(after_clause)[:4])
    negated = bool(_NEG_PRE.search(pre) or _NEG_POST.search(post))
    uncertain = bool(_UNCERTAIN.search(pre) or post.lstrip().startswith("?"))
    family = bool(_FAMILY.search(clause))
    return negated, uncertain, family


def extract_entities(text: str) -> List[Entity]:
    entities: List[Entity] = []
    for s_idx, (offset, sent) in enumerate(split_sentences(text)):
        cands = []
        for cat, concept, pat in _COMPILED:
            for m in pat.finditer(sent):
                cands.append((m.start(), m.end(), cat, concept))
        # longest span wins; drop anything overlapping an already-chosen span
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
        chosen: List[Tuple[int, int, str, str]] = []
        for c in cands:
            if all(c[1] <= o[0] or c[0] >= o[1] for o in chosen):
                chosen.append(c)
        for a, b, cat, concept in sorted(chosen):
            neg, unc, fam = _context(sent, a, b)
            if concept == "family history of epilepsy":
                fam = True
            entities.append(Entity(concept, cat, sent[a:b], s_idx, offset + a, offset + b,
                                   negated=neg, uncertain=unc, family=fam))
    return entities


_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10}


def _num(tok: str) -> Optional[float]:
    tok = tok.lower()
    if tok in _WORDNUM:
        return float(_WORDNUM[tok])
    try:
        return float(tok)
    except ValueError:
        return None


def extract_attributes(text: str) -> Dict:
    attrs: Dict = {}
    m = _AGE_SEX.search(text)
    if m:
        sex = m.group(2).lower()
        attrs["age"] = int(m.group(1))
        attrs["sex"] = "male" if sex in ("male", "man", "boy", "m") else "female"
    freqs = [{"count": _num(f.group(1)), "count_text": f.group(1), "per": f.group(2).lower(),
              "text": f.group(0)} for f in _FREQ.finditer(text)]
    if freqs:
        attrs["seizure_frequency"] = freqs
    durs = [{"value": _num(d.group(1)), "unit": d.group(2).lower(), "text": d.group(0)}
            for d in _DUR.finditer(text)]
    if durs:
        attrs["durations"] = durs
    return attrs
