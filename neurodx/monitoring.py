"""Drift and performance monitoring.

Three signals, compared against what the model saw in training:

1. Data drift – compact per-window EEG features (line length and log power in
   µV, i.e. *before* per-recording normalisation, so amplifier gain / unit /
   site changes show up; relative band powers; spectral entropy), averaged
   over the channels that are present. The training
   reference is saved next to each model; every analysed session appends a
   sample of its windows. Measured with PSI (decile bins of the reference) and
   the two-sample Kolmogorov–Smirnov test.
2. Prediction drift – distribution of window seizure probabilities.
3. Outcome tracking – clinician feedback scores from the Phase 4 policy history,
   i.e. real-world performance, which is the signal that matters most.

PSI < 0.10 stable · 0.10–0.25 watch · > 0.25 drift (common rule of thumb).
With thousands of windows PSI/KS also flag shifts too small to matter, so a
feature is only flagged when its median also moves by a practical amount:
effect = |Δmedian| / max(reference IQR, 10 % of |reference median|) ≥ 0.5.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import signal, stats

from .features import BANDS

MONITOR_FEATURES = ["line_length", "log_power"] + [f"rel_{b}" for b in BANDS] + ["spectral_entropy"]


def window_profile(X: np.ndarray, sfreq: float, max_windows: int = 300, seed: int = 0,
                   scale: Optional[np.ndarray] = None) -> np.ndarray:
    """(n_windows, len(MONITOR_FEATURES)) channel-averaged features of a sample of windows.
    `scale` (per-channel µV, from the Data Agent) restores physical amplitude."""
    if len(X) > max_windows:
        X = X[np.sort(np.random.default_rng(seed).choice(len(X), max_windows, replace=False))]
    if len(X) > 128:                                   # bounded memory
        return np.concatenate([window_profile(X[i:i + 128], sfreq, 128, seed, scale)
                               for i in range(0, len(X), 128)])
    X = X.astype(np.float64)
    if scale is not None:
        X = X * np.asarray(scale, np.float64)[None, :, None]
    ll = np.abs(np.diff(X, axis=-1)).mean(axis=-1)
    logp = np.log(X.var(axis=-1) + 1e-8)
    f, psd = signal.welch(X, fs=sfreq, nperseg=min(X.shape[-1], int(sfreq * 2)), axis=-1)
    m = (f >= 0.5) & (f <= 40)
    tot = psd[..., m].sum(-1) + 1e-12
    rel = [np.log(psd[..., (f >= lo) & (f < hi)].sum(-1) / tot + 1e-8) for lo, hi in BANDS.values()]
    pn = psd[..., m] / tot[..., None]
    ent = -(pn * np.log(pn + 1e-12)).sum(-1) / np.log(m.sum())
    feats = np.stack([ll, logp, *rel, ent], axis=-1)            # (n, ch, k)
    present = X.std(axis=-1) > 1e-6                              # ignore zero-filled channels
    w = present[..., None].astype(float)
    return (feats * w).sum(1) / np.maximum(w.sum(1), 1)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


MIN_EFFECT = 0.5


def _status(v: float) -> str:
    return "stable" if v < 0.10 else "watch" if v < 0.25 else "drift"


def effect_size(ref: np.ndarray, cur: np.ndarray) -> float:
    q25, med, q75 = np.percentile(ref, [25, 50, 75])
    denom = max(q75 - q25, 0.1 * abs(med), 1e-6)
    return float(abs(np.median(cur) - med) / denom)


def save_reference(model_path: Path, features: np.ndarray, proba: np.ndarray) -> Path:
    """features: window_profile rows from the training recordings (natural prevalence)."""
    path = Path(model_path) / "reference_profile.npz"
    np.savez_compressed(path, features=np.asarray(features, np.float32),
                        proba=np.asarray(proba, np.float32))
    return path


class MonitoringStore:
    """Per-session samples of window features and probabilities (npz per session)."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, session_id: str, model: str, features: np.ndarray, proba: np.ndarray,
            created_at: str) -> None:
        np.savez_compressed(self.dir / f"{session_id}.npz", features=features,
                            proba=np.asarray(proba, np.float32), model=model, created_at=created_at)

    def recent(self, n_sessions: int = 50, model: Optional[str] = None):
        files = sorted(self.dir.glob("*.npz"), key=lambda p: p.stat().st_mtime)[::-1]
        feats, probas, ids = [], [], []
        for f in files:
            z = np.load(f)
            if model and str(z["model"]) != model:
                continue
            feats.append(z["features"])
            probas.append(z["proba"])
            ids.append(f.stem)
            if len(ids) >= n_sessions:
                break
        if not ids:
            return None, None, []
        return np.concatenate(feats), np.concatenate(probas), ids


def drift_report(reference: Path, store: MonitoringStore, model: str, n_sessions: int = 50,
                 policy_history: Optional[List[Dict]] = None, min_windows: int = 100) -> Dict:
    report: Dict = {"model": model, "thresholds": {"watch": 0.10, "drift": 0.25}}
    if not Path(reference).exists():
        report.update(status="no_reference",
                      message=f"No training reference for '{model}'. Retrain to create one.")
        return report
    ref = np.load(reference)
    cur_f, cur_p, ids = store.recent(n_sessions, model)
    report["sessions"] = len(ids)
    if cur_f is None or len(cur_f) < min_windows:
        report.update(status="insufficient_data",
                      message=f"Need ≥{min_windows} monitored windows; have {0 if cur_f is None else len(cur_f)}.")
    else:
        feats = {}
        for i, name in enumerate(MONITOR_FEATURES):
            p = psi(ref["features"][:, i], cur_f[:, i])
            ks = stats.ks_2samp(ref["features"][:, i], cur_f[:, i])
            eff = effect_size(ref["features"][:, i], cur_f[:, i])
            feats[name] = {"psi": round(p, 4), "effect": round(eff, 3),
                           "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                           "status": _status(p) if eff >= MIN_EFFECT else "stable",
                           "ref_median": round(float(np.median(ref["features"][:, i])), 4),
                           "cur_median": round(float(np.median(cur_f[:, i])), 4)}
        pred_psi = psi(ref["proba"], cur_p)
        pred_shift = abs(float(cur_p.mean()) - float(ref["proba"].mean()))
        pred_status = _status(pred_psi) if pred_shift >= 0.05 else "stable"
        order = ["stable", "watch", "drift"]
        statuses = [v["status"] for v in feats.values()] + [pred_status]
        worst = max(max(v["psi"] for v in feats.values()), pred_psi)
        report.update(
            status=max(statuses, key=order.index), max_psi=round(worst, 4),
            windows=int(len(cur_f)), features=feats,
            prediction={"psi": round(pred_psi, 4), "status": pred_status,
                        "mean_shift": round(pred_shift, 4),
                        "ref_positive_rate": round(float((ref["proba"] >= 0.5).mean()), 4),
                        "cur_positive_rate": round(float((cur_p >= 0.5).mean()), 4)})
    if policy_history:
        r = [h["chosen_reward"] for h in policy_history if h.get("chosen_reward") is not None]
        if r:
            recent, older = r[-20:], r[:-20]
            report["outcomes"] = {"feedback_sessions": len(r),
                                  "mean_score_recent": round(float(np.mean(recent)), 4),
                                  "mean_score_before": round(float(np.mean(older)), 4) if older else None}
    return report


def emit_drift_metrics(report: Dict) -> None:
    from .observability import emf
    m = {}
    if "max_psi" in report:
        m["MaxPSI"] = report["max_psi"]
        m["PredictionPSI"] = report["prediction"]["psi"]
    if report.get("outcomes"):
        m["FeedbackScore"] = report["outcomes"]["mean_score_recent"]
    if m:
        emf(m, {"Model": report["model"]})


def save_report(report: Dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=float))
    return path
