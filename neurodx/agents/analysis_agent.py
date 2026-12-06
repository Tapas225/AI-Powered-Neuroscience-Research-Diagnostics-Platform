"""Analysis Agent: per-window seizure probability -> detected events.

Also computes a model-agnostic channel x time activity map (line length,
z-scored against the recording's own baseline) that the Diagnostics Agent
renders as the EEG heatmap.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import AnalysisConfig
from ..features import line_length
from ..models.base import SeizureModel
from .base import Agent
from .data_agent import Segments


@dataclass
class SeizureEvent:
    onset_sec: float
    offset_sec: float
    peak_probability: float
    mean_probability: float
    top_channels: List[str]

    @property
    def duration_sec(self) -> float:
        return self.offset_sec - self.onset_sec

    def to_dict(self) -> Dict:
        return {**asdict(self), "duration_sec": round(self.duration_sec, 2)}


@dataclass
class AnalysisResult:
    model_name: str
    starts: np.ndarray
    window_sec: float
    raw_proba: np.ndarray
    proba: np.ndarray                  # smoothed
    events: List[SeizureEvent]
    activity: np.ndarray               # (n_channels, n_windows)
    ch_names: List[str]
    threshold: float
    good: np.ndarray
    model_metrics: Dict = field(default_factory=dict)

    @property
    def seizure_probability(self) -> float:
        """Recording-level probability that a seizure is present."""
        p = self.proba[self.good] if self.good.any() else self.proba
        return float(p.max()) if p.size else 0.0

    @property
    def seizure_detected(self) -> bool:
        return len(self.events) > 0

    def summary(self) -> Dict:
        return {
            "model": self.model_name,
            "seizure_detected": self.seizure_detected,
            "seizure_probability": round(self.seizure_probability, 4),
            "n_events": len(self.events),
            "events": [e.to_dict() for e in self.events],
            "threshold": self.threshold,
            "windows_analysed": int(len(self.proba)),
            "windows_rejected_quality": int((~self.good).sum()),
            "fraction_time_flagged": round(float((self.proba >= self.threshold).mean()), 4)
            if len(self.proba) else 0.0,
        }


def smooth(p: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    if k == 1 or len(p) < k:
        return np.asarray(p, float).copy()
    pad = np.pad(p, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def detect_spans(starts: np.ndarray, p: np.ndarray, good: np.ndarray, window_sec: float,
                 threshold: float, min_event_sec: float, merge_gap_sec: float) -> List[Tuple[int, int]]:
    """Window-index spans (i, j) of events in already-smoothed probabilities.
    Pure function so the adaptive policy can replay any setting offline."""
    positive = (p >= threshold) & good
    runs, i = [], 0
    while i < len(positive):
        if not positive[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(positive) and positive[j + 1]:
            j += 1
        runs.append([i, j])
        i = j + 1
    merged: List[List[int]] = []
    for r in runs:
        if merged and starts[r[0]] - (starts[merged[-1][1]] + window_sec) <= merge_gap_sec:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(i, j) for i, j in merged
            if float(starts[j] + window_sec - starts[i]) >= min_event_sec]


class AnalysisAgent(Agent):
    name = "analysis_agent"

    def __init__(self, model: SeizureModel, config: Optional[AnalysisConfig] = None):
        super().__init__()
        self.model = model
        self.cfg = config or AnalysisConfig()

    def smooth(self, p: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        return smooth(p, self.cfg.smoothing_windows if k is None else k)

    def activity_map(self, seg: Segments) -> np.ndarray:
        ll = line_length(seg.X).T                               # (ch, windows)
        base = np.median(ll, axis=1, keepdims=True)
        mad = np.median(np.abs(ll - base), axis=1, keepdims=True) * 1.4826 + 1e-6
        return np.clip((ll - base) / mad, -5, 20)

    def find_events(self, starts, p, good, activity, ch_names, win: float,
                    threshold: Optional[float] = None) -> List[SeizureEvent]:
        thr = self.cfg.threshold if threshold is None else threshold
        out = []
        for i, j in detect_spans(starts, p, good, win, thr, self.cfg.min_event_sec,
                                 self.cfg.merge_gap_sec):
            ch_score = activity[:, i:j + 1].mean(axis=1)
            top = [ch_names[k] for k in np.argsort(ch_score)[::-1][:3]]
            out.append(SeizureEvent(
                onset_sec=round(float(starts[i]), 2), offset_sec=round(float(starts[j] + win), 2),
                peak_probability=round(float(p[i:j + 1].max()), 4),
                mean_probability=round(float(p[i:j + 1].mean()), 4),
                top_channels=top,
            ))
        return out

    def run(self, seg: Segments, threshold: Optional[float] = None,
            smoothing: Optional[int] = None, raw: Optional[np.ndarray] = None,
            model: Optional[SeizureModel] = None) -> AnalysisResult:
        """`threshold`/`smoothing`/`model` override the defaults (set by the
        adaptive policy); `raw` reuses already-computed window probabilities."""
        model = model or self.model
        good = seg.good if seg.good is not None else np.ones(len(seg), bool)
        if raw is None:
            raw = model.predict_proba(seg.X) if len(seg) else np.zeros(0)
        raw = np.where(good, raw, 0.0)
        thr = self.cfg.threshold if threshold is None else float(threshold)
        p = self.smooth(raw, smoothing)
        activity = self.activity_map(seg)
        events = self.find_events(seg.starts, p, good, activity, seg.ch_names, seg.window_sec, thr)
        return AnalysisResult(
            model_name=model.name, starts=seg.starts, window_sec=seg.window_sec,
            raw_proba=raw, proba=p, events=events, activity=activity,
            ch_names=seg.ch_names, threshold=thr, good=good,
            model_metrics=model.metrics,
        )
