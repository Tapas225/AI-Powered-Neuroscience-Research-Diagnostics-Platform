"""Per-recording feature cache for large classical-model benchmarks.

Preprocessing + feature extraction dominate the cost of a leave-one-patient-out
run (every recording is touched once per fold). For classical models the
features do not depend on the model, so we compute them once per recording, in
parallel, and keep them on disk:

  <cache_dir>/<patient>/<recording>.npz  features (n_windows, 216) float32,
                                         starts, good, y, window_sec, seizures,
                                         train_idx (training subsample)
"""
from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .agents.data_agent import DataAgent, Segments
from .config import PreprocessConfig
from .features import FEATURE_VERSION, extract_features

log = logging.getLogger("neurodx.feature_cache")


@dataclass
class CachedRecording:
    recording_id: str
    patient_id: str
    features: np.ndarray
    starts: np.ndarray
    good: np.ndarray
    y: np.ndarray
    window_sec: float
    seizures: List
    train_idx: np.ndarray

    def segments(self) -> Segments:
        """Lightweight Segments (no samples) for event-level scoring."""
        return Segments(X=np.empty((len(self.starts), 0, 0), np.float32), starts=self.starts,
                        window_sec=self.window_sec, sfreq=0.0, ch_names=[], y=self.y, good=self.good)


def _key(pre: PreprocessConfig, background_ratio: float) -> str:
    raw = f"{FEATURE_VERSION}|{pre}|{background_ratio}"
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def _compute(args):
    rec, path, pre, background_ratio, seed = args
    try:
        seg = DataAgent(pre).run(rec)
    except ValueError as exc:                     # unusable montage etc.
        log.warning("skip %s: %s", rec.recording_id, exc)
        return None
    F = extract_features(seg.X, seg.sfreq).astype(np.float32)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(seg.good & (seg.y == 1))
    neg = np.flatnonzero(seg.good & (seg.y == 0))
    n_neg = int(max(len(pos), 1) * background_ratio)
    if len(neg) > n_neg:
        neg = rng.choice(neg, n_neg, replace=False)
    train_idx = np.sort(np.concatenate([pos, neg]))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=F, starts=seg.starts, good=seg.good, y=seg.y,
             window_sec=seg.window_sec, seizures=np.array(rec.seizures, dtype=float).reshape(-1, 2),
             train_idx=train_idx)
    return str(path)


def build_cache(recordings: Sequence, cache_dir: Path, pre: Optional[PreprocessConfig] = None,
                background_ratio: float = 10.0, workers: int = 2) -> List[CachedRecording]:
    pre = pre or PreprocessConfig()
    root = Path(cache_dir) / _key(pre, background_ratio)
    jobs, out_paths = [], []
    for i, rec in enumerate(recordings):
        pid = str(rec.meta.get("patient_id", rec.recording_id))
        path = root / pid / f"{rec.recording_id}.npz"
        out_paths.append((rec, pid, path))
        if not path.exists():
            jobs.append((rec, path, pre, background_ratio, i))
    if jobs:
        log.info("feature cache: computing %d of %d recordings with %d workers", len(jobs), len(recordings), workers)
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                for k, _ in enumerate(ex.map(_compute, jobs, chunksize=1), 1):
                    if k % 10 == 0:
                        log.info("feature cache: %d/%d", k, len(jobs))
        else:
            for j in jobs:
                _compute(j)
    cached = []
    for rec, pid, path in out_paths:
        if not path.exists():
            continue
        z = np.load(path)
        cached.append(CachedRecording(rec.recording_id, pid, z["features"], z["starts"], z["good"].astype(bool),
                                      z["y"], float(z["window_sec"]),
                                      [tuple(map(float, s)) for s in z["seizures"]], z["train_idx"]))
    return cached
