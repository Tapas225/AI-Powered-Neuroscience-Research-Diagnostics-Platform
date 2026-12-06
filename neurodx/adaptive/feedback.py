"""Clinician feedback on a session and the reward it implies.

Feedback vocabulary (per session):
  verdict        "agree" | "disagree" | "partial"
  events         [{"index": 1, "label": "confirmed" | "false_alarm"}]  (1-based, as in the report)
  missed         [{"onset_sec": 300, "offset_sec": 340}]               seizures the system missed
  reviewed_all   True if the reviewer checked the whole recording, so any
                 unconfirmed detection counts as a false alarm
A bare "agree" means: every detection confirmed, nothing missed, full review.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Interval = Tuple[float, float]
POSITIVE_MERGE_GAP_SEC = 10.0


@dataclass
class Feedback:
    session_id: str
    verdict: str = "partial"
    events: List[Dict] = field(default_factory=list)
    missed: List[Dict] = field(default_factory=list)
    reviewed_all: bool = False
    reviewer: str = ""
    comment: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def validate(self, n_events: int) -> None:
        if self.verdict not in ("agree", "disagree", "partial"):
            raise ValueError("verdict must be agree, disagree or partial")
        for e in self.events:
            if e.get("label") not in ("confirmed", "false_alarm"):
                raise ValueError("event label must be 'confirmed' or 'false_alarm'")
            if not 1 <= int(e.get("index", 0)) <= n_events:
                raise ValueError(f"event index must be between 1 and {n_events}")
        for m in self.missed:
            if float(m["offset_sec"]) <= float(m["onset_sec"]):
                raise ValueError("missed seizure offset must be after onset")
        if self.verdict == "disagree" and not (self.events or self.missed):
            raise ValueError("'disagree' needs details: label events and/or add missed seizures")

    def to_dict(self) -> Dict:
        return asdict(self)


def labels_from_feedback(fb: Feedback, events: Sequence[Dict]) -> Tuple[List[Interval], List[Interval], bool]:
    """-> (positive intervals, negative intervals, reviewed_all)."""
    pos: List[Interval] = []
    neg: List[Interval] = []
    reviewed = fb.reviewed_all
    labelled = {int(e["index"]): e["label"] for e in fb.events}
    if fb.verdict == "agree" and not labelled and not fb.missed:
        labelled = {i + 1: "confirmed" for i in range(len(events))}
        reviewed = True
    for idx, label in labelled.items():
        ev = events[idx - 1]
        span = (float(ev["onset_sec"]), float(ev["offset_sec"]))
        (pos if label == "confirmed" else neg).append(span)
    pos += [(float(m["onset_sec"]), float(m["offset_sec"])) for m in fb.missed]
    # confirmed pieces of one seizure (split detections) count as one seizure
    return merge_intervals(pos, gap=POSITIVE_MERGE_GAP_SEC), merge_intervals(neg), reviewed


def merge_intervals(spans: Sequence[Interval], gap: float = 0.0) -> List[Interval]:
    """Union of overlapping spans: two confirmed detections of one seizure are one seizure."""
    out: List[List[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlaps(a: Interval, b: Interval) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def score_detections(detected: Sequence[Interval], positives: Sequence[Interval],
                     negatives: Sequence[Interval], reviewed_all: bool,
                     w_fp: float = 1.0, w_fn: float = 2.0) -> Dict:
    """Event-level outcome of one set of detections against clinician labels.
    reward = TP / (TP + w_fp*FP + w_fn*FN) in [0, 1]; 1 when there was nothing
    to find and nothing was flagged. Misses cost more than false alarms by default."""
    tp = sum(any(_overlaps(p, d) for d in detected) for p in positives)
    fn = len(positives) - tp
    fp = 0
    for d in detected:
        if any(_overlaps(d, p) for p in positives):
            continue
        if reviewed_all or any(_overlaps(d, n) for n in negatives):
            fp += 1
    denom = tp + w_fp * fp + w_fn * fn
    reward = 1.0 if denom == 0 else tp / denom
    return {"tp": tp, "fp": fp, "fn": fn, "reward": round(float(reward), 4)}


class FeedbackStore:
    """Append-only JSONL log of all feedback (auditable)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, fb: Feedback, extra: Optional[Dict] = None) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps({**fb.to_dict(), **(extra or {})}) + "\n")

    def all(self) -> List[Dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def for_session(self, session_id: str) -> List[Dict]:
        return [f for f in self.all() if f["session_id"] == session_id]
