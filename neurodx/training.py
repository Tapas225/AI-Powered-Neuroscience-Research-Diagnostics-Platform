"""Dataset assembly, patient-wise split, training and evaluation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score)

from .agents.data_agent import DataAgent
from .config import PreprocessConfig
from .data.recording import EEGRecording
from .models import create_model
from .models.base import SeizureModel

log = logging.getLogger("neurodx.training")


@dataclass
class WindowDataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray      # patient id per window
    profile: Optional[np.ndarray] = None   # monitoring features, all recordings (drift reference)


def build_dataset(recordings: Iterable[EEGRecording], config: Optional[PreprocessConfig] = None,
                  background_ratio: Optional[float] = 10.0, seed: int = 0) -> WindowDataset:
    """Preprocess + window every recording. CHB-MIT is ~99% non-seizure, so
    background windows are subsampled to `background_ratio` x seizure windows
    per recording (None keeps everything)."""
    agent = DataAgent(config)
    rng = np.random.default_rng(seed)
    from .monitoring import window_profile

    Xs, ys, gs, profs = [], [], [], []
    for rec in recordings:
        seg = agent.run(rec)
        # drift reference: all good windows at the recording's natural seizure prevalence, in µV
        profs.append(window_profile(seg.X[seg.good], seg.sfreq, max_windows=300, scale=seg.scale))
        keep = seg.good.copy()
        pos = np.flatnonzero(keep & (seg.y == 1))
        neg = np.flatnonzero(keep & (seg.y == 0))
        if background_ratio is not None:
            n_neg = int(max(len(pos), 1) * background_ratio)
            if len(neg) > n_neg:
                neg = rng.choice(neg, n_neg, replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
        Xs.append(seg.X[idx])
        ys.append(seg.y[idx])
        gs.append(np.full(len(idx), rec.meta.get("patient_id", rec.recording_id)))
        log.info("%s: %d seizure / %d background windows", rec.recording_id, len(pos), len(neg))
    if not Xs:
        raise ValueError("No recordings provided")
    return WindowDataset(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs),
                         np.concatenate(profs))


def patient_split(ds: WindowDataset, test_patients: Optional[Sequence[str]] = None,
                  test_frac: float = 0.25, seed: int = 0):
    """Hold out whole patients so evaluation measures generalisation to new people."""
    patients = np.unique(ds.groups)
    if test_patients is None:
        rng = np.random.default_rng(seed)
        n_test = max(1, int(round(len(patients) * test_frac)))
        if len(patients) < 2:
            raise ValueError("Need >= 2 patients for a patient-wise split")
        test_patients = rng.choice(patients, n_test, replace=False)
    test_mask = np.isin(ds.groups, list(test_patients))
    tr = WindowDataset(ds.X[~test_mask], ds.y[~test_mask], ds.groups[~test_mask])
    te = WindowDataset(ds.X[test_mask], ds.y[test_mask], ds.groups[test_mask])
    return tr, te


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)), "positives": int(y_true.sum()),
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),   # = recall
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": f1_score(y_true, pred, zero_division=0),
        "threshold": threshold,
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = roc_auc_score(y_true, proba)
        out["auprc"] = average_precision_score(y_true, proba)
    return {k: float(v) for k, v in out.items()}


def train_model(name: str, recordings: List[EEGRecording], model_dir: Path,
                config: Optional[PreprocessConfig] = None, test_patients=None,
                background_ratio: Optional[float] = 10.0, **params) -> SeizureModel:
    config = config or PreprocessConfig()
    ds = build_dataset(recordings, config, background_ratio)
    train, test = patient_split(ds, test_patients)
    log.info("train: %d windows (%d seizure) | test: %d windows (%d seizure), patients=%s",
             len(train.y), train.y.sum(), len(test.y), test.y.sum(), sorted(set(test.groups)))
    model = create_model(name, sfreq=config.target_sfreq, **params)
    model.fit(train.X, train.y)
    test_proba = model.predict_proba(test.X)
    model.metrics["test"] = evaluate(test.y, test_proba)
    # event-level threshold calibration on the held-out patients' full recordings.
    # (Use `neurodx benchmark` for an unbiased estimate: there calibration never sees the test patient.)
    from .evaluation import calibrate_threshold, score_recordings
    held = set(map(str, test.groups))
    test_recs = [r for r in recordings if str(r.meta.get("patient_id", r.recording_id)) in held]
    if test_recs and any(r.seizures for r in test_recs):
        cal = calibrate_threshold(score_recordings(model, test_recs, config))
        model.metrics["calibrated_threshold"] = cal["threshold"]
        model.metrics["calibration_curve"] = cal["curve"]
    model.metrics["test_patients"] = sorted(map(str, set(test.groups)))
    model.metrics["n_train_windows"] = int(len(train.y))
    # refit on everything so the deployed model sees all patients
    model.fit(ds.X, ds.y)
    path = model.save(model_dir)
    # reference profile for drift monitoring: training-data features + held-out probabilities
    from .monitoring import save_reference
    save_reference(path, ds.profile, test_proba)
    return model
