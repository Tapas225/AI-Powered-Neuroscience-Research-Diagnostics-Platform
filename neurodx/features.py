"""Hand-crafted EEG features for the classical-ML baselines.

Per channel: line length, variance, log relative band power (delta, theta,
alpha, beta, gamma-low), spectral entropy, Hjorth mobility & complexity,
skewness, kurtosis.
"""
from __future__ import annotations

from typing import List

import numpy as np
from scipy import signal, stats

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
FEATURE_VERSION = 2   # bump whenever the feature set changes; saved models record it
PER_CHANNEL = ["line_length", "log_var"] + [f"rel_{b}" for b in BANDS] + \
              ["spectral_entropy", "hjorth_mob", "hjorth_comp", "skew", "kurt"]


def line_length(X: np.ndarray) -> np.ndarray:
    """Mean absolute first difference; X (..., samples)."""
    return np.abs(np.diff(X, axis=-1)).mean(axis=-1)


def extract_features(X: np.ndarray, sfreq: float, chunk: int = 128) -> np.ndarray:
    """X: (n_windows, n_channels, n_samples) -> (n_windows, n_channels * 12).
    Processed in chunks of windows so memory stays bounded for long recordings."""
    if len(X) > chunk:
        return np.concatenate([_features(X[i:i + chunk], sfreq) for i in range(0, len(X), chunk)])
    return _features(X, sfreq)


def _features(X: np.ndarray, sfreq: float) -> np.ndarray:
    X = X.astype(np.float64)
    ll = line_length(X)
    var = X.var(axis=-1)
    logvar = np.log(var + 1e-8)

    nperseg = min(X.shape[-1], int(sfreq * 2))
    freqs, psd = signal.welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    total_mask = (freqs >= 0.5) & (freqs <= 40)
    total = psd[..., total_mask].sum(axis=-1) + 1e-12
    rel = [np.log(psd[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1) / total + 1e-8)
           for lo, hi in BANDS.values()]

    band = psd[..., total_mask]
    pn = band / (band.sum(axis=-1, keepdims=True) + 1e-12)
    spec_entropy = -(pn * np.log(pn + 1e-12)).sum(axis=-1) / np.log(pn.shape[-1])  # 0..1

    d1 = np.diff(X, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = var + 1e-12, d1.var(axis=-1) + 1e-12, d2.var(axis=-1) + 1e-12
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / mobility

    skew = np.nan_to_num(stats.skew(X, axis=-1))
    kurt = np.nan_to_num(stats.kurtosis(X, axis=-1))

    feats = np.stack([ll, logvar, *rel, spec_entropy, mobility, complexity, skew, kurt], axis=-1)
    return feats.reshape(X.shape[0], -1).astype(np.float32)


def feature_names(ch_names: List[str]) -> List[str]:
    return [f"{ch}:{f}" for ch in ch_names for f in PER_CHANNEL]
