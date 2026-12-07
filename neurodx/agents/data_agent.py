"""Data Agent: EEG preprocessing.

montage alignment -> resample -> band-pass + notch -> robust normalisation
-> sliding-window segmentation (+ labels when seizure annotations exist)
-> per-window quality flags.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import List, Optional

import numpy as np
from scipy import signal

from ..config import PreprocessConfig
from ..data.recording import EEGRecording, normalize_channel_name
from .base import Agent


@dataclass
class Segments:
    """Windowed EEG ready for models."""

    X: np.ndarray                 # (n_windows, n_channels, n_samples) float32, robust-z
    starts: np.ndarray            # window start times (s)
    window_sec: float
    sfreq: float
    ch_names: List[str]
    y: Optional[np.ndarray] = None        # (n_windows,) 0/1 seizure (ictal) when annotated
    phase: Optional[np.ndarray] = None    # 0 inter-ictal, 1 pre-ictal, 2 ictal
    good: Optional[np.ndarray] = None     # (n_windows,) bool quality mask
    signal: Optional[np.ndarray] = None   # full preprocessed signal (ch, samples)
    missing_channels: List[str] = field(default_factory=list)
    scale: Optional[np.ndarray] = None    # per-channel µV scale removed by normalisation
    recording_id: str = "recording"

    def __len__(self) -> int:
        return self.X.shape[0]


class DataAgent(Agent):
    name = "data_agent"

    def __init__(self, config: Optional[PreprocessConfig] = None):
        super().__init__()
        self.cfg = config or PreprocessConfig()

    # ---- steps -----------------------------------------------------------
    def align_montage(self, rec: EEGRecording):
        """Reorder to the canonical montage; zero-fill missing channels."""
        index = {}
        for i, name in enumerate(rec.ch_names):
            index.setdefault(normalize_channel_name(name), i)
        data = rec.data          # read once (lazy recordings load from disk on access)
        out = np.zeros((len(self.cfg.channels), data.shape[1]), dtype=np.float64)
        missing = []
        for j, ch in enumerate(self.cfg.channels):
            if ch in index:
                out[j] = data[index[ch]]
            else:
                missing.append(ch)
        if len(missing) == len(self.cfg.channels):
            raise ValueError(
                "None of the expected channels were found. "
                f"Expected e.g. {self.cfg.channels[:4]}..., got {rec.ch_names[:4]}..."
            )
        if missing:
            self.log.warning("%s: %d channels missing, zero-filled: %s",
                             rec.recording_id, len(missing), missing)
        return out, missing

    def resample(self, x: np.ndarray, sfreq: float) -> np.ndarray:
        target = self.cfg.target_sfreq
        if abs(sfreq - target) < 1e-6:
            return x
        up, down = int(round(target)), int(round(sfreq))
        g = gcd(up, down)
        return signal.resample_poly(x, up // g, down // g, axis=1)

    def filter(self, x: np.ndarray, sfreq: float) -> np.ndarray:
        nyq = sfreq / 2.0
        h = min(self.cfg.h_freq, nyq * 0.95)
        sos = signal.butter(4, [self.cfg.l_freq, h], btype="bandpass", fs=sfreq, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=1)
        if self.cfg.line_freq and self.cfg.line_freq < nyq:
            b, a = signal.iirnotch(self.cfg.line_freq, Q=30.0, fs=sfreq)
            x = signal.filtfilt(b, a, x, axis=1)
        return x

    def normalize(self, x: np.ndarray, return_scale: bool = False):
        """Robust per-channel z-score (median / IQR), so seizures stay large
        relative to the patient's own background."""
        med = np.median(x, axis=1, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
        scale = (q75 - q25) / 1.349
        scale[scale < 1e-9] = 1.0           # zero-filled / flat channels
        z = np.clip((x - med) / scale, -self.cfg.clip_z, self.cfg.clip_z).astype(np.float32)
        return (z, scale.ravel()) if return_scale else z

    def segment(self, x: np.ndarray, sfreq: float):
        win = int(round(self.cfg.window_sec * sfreq))
        step = int(round(self.cfg.step_sec * sfreq))
        n = x.shape[1]
        if n < win:
            raise ValueError(f"Recording ({n / sfreq:.1f}s) shorter than one window "
                             f"({self.cfg.window_sec}s)")
        idx = np.arange(0, n - win + 1, step)
        x = np.asarray(x, dtype=np.float32)
        X = np.empty((len(idx), x.shape[0], win), dtype=np.float32)   # one float32 copy, no temps
        for k, i in enumerate(idx):
            X[k] = x[:, i:i + win]
        return X, idx / sfreq

    PHASES = ("inter-ictal", "pre-ictal", "ictal")

    @staticmethod
    def phase_labels(starts: np.ndarray, window_sec: float, seizures, preictal_sec: float,
                     ictal: np.ndarray) -> np.ndarray:
        """3-class labels for seizure *prediction*: windows ending within
        `preictal_sec` before an onset are pre-ictal; ictal wins over pre-ictal."""
        phase = np.zeros(len(starts), dtype=np.int64)
        ends = starts + window_sec
        for on, _ in seizures:
            phase[(ends <= on) & (ends > on - preictal_sec)] = 1
        phase[ictal == 1] = 2
        return phase

    @staticmethod
    def label(starts: np.ndarray, window_sec: float, seizures, min_overlap: float = 0.5):
        y = np.zeros(len(starts), dtype=np.int64)
        for on, off in seizures:
            overlap = np.clip(np.minimum(starts + window_sec, off) - np.maximum(starts, on), 0, None)
            y[overlap >= min_overlap * window_sec] = 1
        return y

    def quality(self, X: np.ndarray, present: np.ndarray) -> np.ndarray:
        """Window is bad if most present channels are flat or railed (stuck at
        the clip limit for most of the window). Large-but-varying seizure
        activity is deliberately *not* flagged."""
        Xp = X[:, present]
        flat = Xp.std(axis=2) < 1e-3
        railed = (np.abs(Xp) >= self.cfg.clip_z * 0.999).mean(axis=2) > 0.5
        bad_frac = (flat | railed).mean(axis=1)
        return bad_frac < 0.5

    # ---- entry point -----------------------------------------------------
    def run(self, rec: EEGRecording) -> Segments:
        x, missing = self.align_montage(rec)
        x = self.resample(x, rec.sfreq)
        sfreq = self.cfg.target_sfreq
        x = self.filter(x, sfreq)
        x, scale = self.normalize(x, return_scale=True)          # float32 from here on
        scale = np.where(np.isin(self.cfg.channels, missing), 0.0, scale)
        X, starts = self.segment(x, sfreq)
        present = np.array([ch not in missing for ch in self.cfg.channels])
        good = self.quality(X, present)
        y = self.label(starts, self.cfg.window_sec, rec.seizures) if rec.seizures is not None else None
        phase = (self.phase_labels(starts, self.cfg.window_sec, rec.seizures, self.cfg.preictal_sec, y)
                 if y is not None else None)
        return Segments(
            X=X, starts=starts, window_sec=self.cfg.window_sec, sfreq=sfreq,
            ch_names=list(self.cfg.channels), y=y, phase=phase, good=good,
            signal=x.astype(np.float32), missing_channels=missing, scale=scale.astype(np.float32),
            recording_id=rec.recording_id,
        )
