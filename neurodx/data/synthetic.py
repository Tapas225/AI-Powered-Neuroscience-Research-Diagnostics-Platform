"""Synthetic CHB-MIT-like EEG with labelled seizures.

Used for tests, CI and the offline demo so the full pipeline runs without
downloading the ~40 GB CHB-MIT dataset. It is *not* a substitute for real
data when reporting model performance.

Background: 1/f noise + posterior alpha + slow drift + mains hum.
Seizure: evolving 3-8 Hz rhythmic spike-and-wave discharge, high amplitude,
starting focally and spreading to neighbouring channels.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..config import CHBMIT_CHANNELS
from .recording import EEGRecording


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.arange(spec.size)
    freqs[0] = 1
    pink = np.fft.irfft(spec / np.sqrt(freqs), n)
    return pink / (pink.std() + 1e-12)


def make_synthetic_recording(
    duration_sec: float = 600.0,
    sfreq: float = 256.0,
    n_seizures: int = 1,
    seizure_sec: tuple = (30.0, 60.0),
    line_freq: float = 60.0,
    seed: Optional[int] = None,
    recording_id: str = "synthetic",
    ch_names: Optional[List[str]] = None,
    seizure_gain: float = 180.0,
    preictal_sec: float = 0.0,
) -> EEGRecording:
    rng = np.random.default_rng(seed)
    ch_names = list(ch_names or CHBMIT_CHANNELS)
    n_ch, n = len(ch_names), int(duration_sec * sfreq)
    t = np.arange(n) / sfreq

    data = np.empty((n_ch, n), dtype=np.float64)
    for c in range(n_ch):
        bg = 25.0 * _pink_noise(rng, n)
        alpha_amp = 12.0 if ("O1" in ch_names[c] or "O2" in ch_names[c]) else 4.0
        alpha = alpha_amp * np.sin(2 * np.pi * rng.uniform(9, 11) * t + rng.uniform(0, 6.28))
        drift = 30.0 * np.sin(2 * np.pi * rng.uniform(0.05, 0.2) * t + rng.uniform(0, 6.28))
        hum = 8.0 * np.sin(2 * np.pi * line_freq * t)
        data[c] = bg + alpha + drift + hum

    seizures = []
    if n_seizures:
        # place seizures in non-overlapping slots, away from the edges
        slots = np.array_split(np.arange(int(0.1 * duration_sec), int(0.9 * duration_sec)), n_seizures)
        for slot in slots:
            dur = rng.uniform(*seizure_sec)
            latest = slot[-1] - dur
            if latest <= slot[0]:
                continue
            onset = rng.uniform(slot[0], latest)
            seizures.append((round(float(onset), 2), round(float(onset + dur), 2)))

    # Optional pre-ictal signature (synthetic only, for exercising the prediction
    # pipeline): sporadic sharp theta transients whose rate and amplitude ramp up
    # over `preictal_sec` before each onset, near the eventual focus.
    if preictal_sec > 0:
        for onset, _ in seizures:
            start = max(0.0, onset - preictal_sec)
            n_tr = int(preictal_sec / 4)
            times = np.sort(start + (onset - start) * np.sqrt(rng.random(n_tr)))  # denser near onset
            focus = rng.integers(0, n_ch)
            for tt in times:
                ramp = (tt - start) / max(onset - start, 1e-6)
                k0 = int(tt * sfreq)
                k1 = min(n, k0 + int(0.4 * sfreq))
                tk = np.arange(k1 - k0) / sfreq
                burst = np.sin(2 * np.pi * 6.0 * tk) * np.hanning(len(tk))
                for c in range(n_ch):
                    dist = min(abs(c - focus), n_ch - abs(c - focus))
                    data[c, k0:k1] += 70.0 * ramp * np.exp(-dist / 3.0) * burst

    for onset, offset in seizures:
        i0, i1 = int(onset * sfreq), int(offset * sfreq)
        ts = t[i0:i1] - onset
        dur = offset - onset
        f0 = rng.uniform(5.0, 8.0)
        freq = f0 - (f0 - 3.0) * ts / dur                       # slows down over time
        phase = 2 * np.pi * np.cumsum(freq) / sfreq
        spikes = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** 0.3  # sharp-ish
        wave = 0.6 * spikes + 0.4 * np.sin(phase - 1.0)
        env = np.minimum(1.0, ts / 5.0) * np.minimum(1.0, (dur - ts) / 3.0)
        focus = rng.integers(0, n_ch)
        for c in range(n_ch):
            dist = min(abs(c - focus), n_ch - abs(c - focus))
            delay = 1.5 * dist                                  # spread
            gain = seizure_gain * np.exp(-dist / 4.0)
            spread_env = env * (ts >= delay)
            data[c, i0:i1] += gain * spread_env * wave

    return EEGRecording(
        data=data.astype(np.float32),
        sfreq=sfreq,
        ch_names=ch_names,
        seizures=seizures,
        recording_id=recording_id,
        meta={"source": "synthetic", "seed": seed},
    )


def make_synthetic_cohort(n_patients: int = 6, recordings_per_patient: int = 2,
                          duration_sec: float = 600.0, seed: int = 0,
                          gain_range: Optional[tuple] = None,
                          preictal_sec: float = 0.0) -> List[EEGRecording]:
    """A small cohort with patient ids in meta, for patient-wise splits.
    `gain_range=(lo, hi)` gives each patient its own seizure amplitude, which makes
    cross-patient generalisation (and benchmarking) much harder than the default."""
    recs = []
    rng = np.random.default_rng(seed)
    for p in range(n_patients):
        gain = float(rng.uniform(*gain_range)) if gain_range else 180.0
        for r in range(recordings_per_patient):
            rec = make_synthetic_recording(
                duration_sec=duration_sec,
                n_seizures=int(rng.integers(1, 3)),
                seed=int(rng.integers(0, 2**31 - 1)),
                recording_id=f"syn{p:02d}_{r:02d}",
                seizure_gain=gain,
                preictal_sec=preictal_sec,
            )
            rec.meta["seizure_gain"] = gain
            rec.meta["patient_id"] = f"syn{p:02d}"
            recs.append(rec)
    return recs
