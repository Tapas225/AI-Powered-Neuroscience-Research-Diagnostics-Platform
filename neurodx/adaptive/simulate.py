"""Simulated clinician, for demos and tests: turns ground-truth annotations
into the feedback a reviewer would give on a session."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple


def simulated_feedback(events: Sequence[Dict], truth: Sequence[Tuple[float, float]],
                       reviewer: str = "simulated-clinician") -> Dict:
    def overlaps(a, b):
        return min(a[1], b[1]) > max(a[0], b[0])

    labelled = []
    for i, ev in enumerate(events, 1):
        span = (ev["onset_sec"], ev["offset_sec"])
        hit = any(overlaps(span, t) for t in truth)
        labelled.append({"index": i, "label": "confirmed" if hit else "false_alarm"})
    missed = [{"onset_sec": a, "offset_sec": b} for a, b in truth
              if not any(overlaps((a, b), (e["onset_sec"], e["offset_sec"])) for e in events)]
    all_ok = all(e["label"] == "confirmed" for e in labelled) and not missed
    return {"verdict": "agree" if all_ok else "disagree" if (missed or labelled) else "agree",
            "events": labelled, "missed": missed, "reviewed_all": True, "reviewer": reviewer}
