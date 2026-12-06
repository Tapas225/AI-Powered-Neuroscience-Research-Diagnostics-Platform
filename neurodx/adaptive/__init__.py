"""Phase 4: learning from clinician feedback."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from ..agents.analysis_agent import detect_spans, smooth
from ..config import AnalysisConfig
from .feedback import Feedback, FeedbackStore, labels_from_feedback, score_detections
from .policy import AdaptivePolicy, Arm, make_arms


def save_probabilities(path: Path, starts: np.ndarray, window_sec: float, good: np.ndarray,
                       raws: Dict[str, np.ndarray]) -> Path:
    """Per-window probabilities of every candidate model — what makes
    counterfactual evaluation of all arms possible later."""
    path = Path(path)
    np.savez_compressed(path, starts=starts, window_sec=window_sec, good=good,
                        **{f"raw__{k}": v.astype(np.float32) for k, v in raws.items()})
    return path


def load_probabilities(path: Path):
    z = np.load(path)
    raws = {k[5:]: z[k] for k in z.files if k.startswith("raw__")}
    return z["starts"], float(z["window_sec"]), z["good"].astype(bool), raws


def counterfactual_rewards(arms: Sequence[Arm], starts: np.ndarray, window_sec: float,
                           good: np.ndarray, raws: Dict[str, np.ndarray], positives, negatives,
                           reviewed_all: bool, cfg: AnalysisConfig, w_fp: float = 1.0,
                           w_fn: float = 2.0) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for arm in arms:
        if arm.model not in raws:
            continue
        raw = np.where(good, raws[arm.model], 0.0)
        p = smooth(raw, arm.smoothing)
        spans = detect_spans(starts, p, good, window_sec, arm.threshold, cfg.min_event_sec,
                             cfg.merge_gap_sec)
        detected = [(float(starts[i]), float(starts[j] + window_sec)) for i, j in spans]
        out[arm.key] = score_detections(detected, positives, negatives, reviewed_all, w_fp, w_fn)
    return out


__all__: List[str] = ["Feedback", "FeedbackStore", "AdaptivePolicy", "Arm", "make_arms",
                      "labels_from_feedback", "score_detections", "counterfactual_rewards",
                      "save_probabilities", "load_probabilities"]
