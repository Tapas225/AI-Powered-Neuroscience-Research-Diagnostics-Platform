"""Seizure *prediction*: warn before onset.

Standard definitions (Winterhalder et al., 2003):
  SPH  seizure prediction horizon – minimum lead time an alarm must give
  SOP  seizure occurrence period – window after the SPH in which the seizure
       must start for the alarm to count as correct
An alarm at time t is correct if a seizure starts in [t + SPH, t + SPH + SOP].
After an alarm, further alarms are suppressed for one SOP (refractory).

Training labels:
  pre-ictal    windows ending in [onset − SPH − SOP, onset − SPH]
  inter-ictal  windows at least `interictal_gap` away from any seizure
  everything else (ictal, post-ictal, the SPH itself, near-seizure) is excluded.

Metrics: sensitivity (seizures preceded by a correct alarm), false alarms per
inter-ictal hour, mean warning time, and the fraction of time spent in warning
(an alarm that is always on is useless). Prediction is far harder than detection
and usually patient-specific; treat results as research signals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agents.analysis_agent import smooth
from .agents.data_agent import DataAgent, Segments
from .config import PreprocessConfig
from .data.recording import EEGRecording
from .models.base import SeizureModel
from .training import WindowDataset


@dataclass
class PredictionConfig:
    sph_sec: float = 300.0            # 5 min horizon
    sop_sec: float = 1800.0           # 30 min occurrence period
    interictal_gap_sec: float = 3600.0
    smoothing_sec: float = 300.0      # risk = moving average over 5 min
    threshold: float = 0.5

    def to_dict(self) -> Dict:
        return asdict(self)


def prediction_labels(starts: np.ndarray, window_sec: float, seizures: Sequence[Tuple[float, float]],
                      cfg: PredictionConfig) -> np.ndarray:
    """1 pre-ictal, 0 inter-ictal, -1 excluded."""
    lab = np.zeros(len(starts), dtype=np.int64)
    ends = starts + window_sec
    for on, off in seizures:
        near = (ends > on - cfg.interictal_gap_sec) & (starts < off + cfg.interictal_gap_sec)
        lab[near] = -1
    for on, _ in seizures:
        pre = (ends > on - cfg.sph_sec - cfg.sop_sec) & (ends <= on - cfg.sph_sec)
        lab[pre] = 1
    return lab


def build_prediction_dataset(recordings: Sequence[EEGRecording], pre: Optional[PreprocessConfig] = None,
                             cfg: Optional[PredictionConfig] = None, max_interictal_ratio: float = 3.0,
                             seed: int = 0) -> WindowDataset:
    pre, cfg = pre or PreprocessConfig(), cfg or PredictionConfig()
    agent, rng = DataAgent(pre), np.random.default_rng(seed)
    Xs, ys, gs = [], [], []
    for rec in recordings:
        seg = agent.run(rec)
        lab = prediction_labels(seg.starts, seg.window_sec, rec.seizures, cfg)
        pos = np.flatnonzero((lab == 1) & seg.good)
        neg = np.flatnonzero((lab == 0) & seg.good)
        if len(neg) > max(len(pos), 1) * max_interictal_ratio:
            neg = rng.choice(neg, int(max(len(pos), 1) * max_interictal_ratio), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
        Xs.append(seg.X[idx]); ys.append(lab[idx])
        gs.append(np.full(len(idx), rec.meta.get("patient_id", rec.recording_id)))
    return WindowDataset(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs))


def risk_and_alarms(seg: Segments, proba: np.ndarray, cfg: PredictionConfig):
    step = float(seg.starts[1] - seg.starts[0]) if len(seg.starts) > 1 else seg.window_sec
    k = max(1, int(round(cfg.smoothing_sec / step)))
    raw = np.where(seg.good, proba, 0.0)
    # causal moving average: the risk at t only uses windows up to t
    c = np.cumsum(np.insert(raw, 0, 0.0))
    idx = np.arange(1, len(raw) + 1)
    lo = np.maximum(0, idx - k)
    risk = (c[idx] - c[lo]) / (idx - lo)
    alarms: List[float] = []
    t_ready = -np.inf
    for i, r in enumerate(risk):
        t = float(seg.starts[i] + seg.window_sec)          # decision time = end of window
        if r >= cfg.threshold and t >= t_ready:
            alarms.append(t)
            t_ready = t + cfg.sop_sec                        # refractory for one SOP
    return risk, alarms


def evaluate_alarms(alarms: Sequence[float], seizures: Sequence[Tuple[float, float]],
                    duration_sec: float, cfg: PredictionConfig) -> Dict:
    correct, predicted, warning = set(), set(), []
    for a in alarms:
        for j, (on, _) in enumerate(seizures):
            if a + cfg.sph_sec <= on <= a + cfg.sph_sec + cfg.sop_sec:
                correct.add(a)
                if j not in predicted:
                    predicted.add(j)
                    warning.append(on - a)
    false = [a for a in alarms if a not in correct]
    # inter-ictal time: recording minus [onset - SPH - SOP, offset + gap] around seizures
    excluded = 0.0
    for on, off in seizures:
        a, b = max(0.0, on - cfg.sph_sec - cfg.sop_sec), min(duration_sec, off + cfg.interictal_gap_sec)
        excluded += max(0.0, b - a)
    inter_h = max(duration_sec - excluded, 0.0) / 3600
    in_warning = min(len(alarms) * cfg.sop_sec, duration_sec) / duration_sec if duration_sec else 0.0
    return {"seizures": len(seizures), "predicted": len(predicted),
            "sensitivity": len(predicted) / len(seizures) if seizures else float("nan"),
            "alarms": len(alarms), "false_alarms": len(false), "interictal_hours": round(inter_h, 3),
            "fpr_per_hour": len(false) / inter_h if inter_h > 0 else float("nan"),
            "mean_warning_sec": float(np.mean(warning)) if warning else float("nan"),
            "time_in_warning": round(in_warning, 4)}


def chance_sensitivity(fpr_per_hour: float, sop_sec: float) -> float:
    """Sensitivity a random (Poisson) predictor with the same alarm rate would reach
    (Schelter et al., 2006) – a predictor is only useful if it clearly beats this."""
    if np.isnan(fpr_per_hour):
        return float("nan")
    return float(1 - np.exp(-fpr_per_hour * sop_sec / 3600))


def predict_recording(model: SeizureModel, seg: Segments, cfg: PredictionConfig, seizures=None) -> Dict:
    proba = model.predict_proba(seg.X) if len(seg) else np.zeros(0)
    risk, alarms = risk_and_alarms(seg, proba, cfg)
    out = {"config": cfg.to_dict(), "model": model.name,
           "max_risk": round(float(risk.max()) if len(risk) else 0.0, 4),
           "alarms": [{"time_sec": round(a, 1),
                       "window_start_sec": round(a + cfg.sph_sec, 1),
                       "window_end_sec": round(a + cfg.sph_sec + cfg.sop_sec, 1)} for a in alarms],
           "risk": risk}
    if seizures is not None:      # [] = annotated seizure-free: still counts false alarms
        dur = float(seg.starts[-1] + seg.window_sec) if len(seg.starts) else 0.0
        out["evaluation"] = evaluate_alarms(alarms, seizures, dur, cfg)
    return out


def train_predictor(name: str, recordings: Sequence[EEGRecording], model_dir, pre: Optional[PreprocessConfig] = None,
                    cfg: Optional[PredictionConfig] = None, test_patients=None, **params) -> SeizureModel:
    """Patient-wise split -> train -> alarm-level evaluation on held-out patients'
    full recordings -> refit on everyone -> save under <model_dir>/prediction/<name>."""
    from pathlib import Path

    from .models import create_model
    from .training import patient_split

    pre, cfg = pre or PreprocessConfig(), cfg or PredictionConfig()
    ds = build_prediction_dataset(recordings, pre, cfg)
    if ds.y.sum() == 0:
        raise ValueError("no pre-ictal windows: recordings need seizures with ≥ SPH+SOP of EEG before them")
    train, test = patient_split(ds, test_patients)
    model = create_model(name, sfreq=pre.target_sfreq, **params).fit(train.X, train.y)
    test_ids = set(map(str, test.groups))
    agent = DataAgent(pre)
    evals = []
    for rec in recordings:
        if str(rec.meta.get("patient_id", rec.recording_id)) in test_ids:
            evals.append(predict_recording(model, agent.run(rec), cfg, list(rec.seizures))["evaluation"])
    agg = {k: sum(e[k] for e in evals) for k in ("seizures", "predicted", "alarms", "false_alarms")}
    hours = sum(e["interictal_hours"] for e in evals)
    agg.update(sensitivity=agg["predicted"] / agg["seizures"] if agg["seizures"] else float("nan"),
               fpr_per_hour=agg["false_alarms"] / hours if hours else float("nan"),
               interictal_hours=round(hours, 3))
    agg["chance_sensitivity"] = chance_sensitivity(agg["fpr_per_hour"], cfg.sop_sec)
    from .training import evaluate
    model.metrics["test_windows"] = evaluate(test.y, model.predict_proba(test.X))
    model.metrics["test_alarms"] = agg
    model.metrics["test_patients"] = sorted(test_ids)
    model.metrics["prediction_config"] = cfg.to_dict()
    model.fit(ds.X, ds.y)
    model.save(Path(model_dir) / "prediction")
    return model


def load_predictor(model_dir, name: str):
    from pathlib import Path

    from .models import load_model
    m = load_model(Path(model_dir) / "prediction", name)
    cfg = PredictionConfig(**m.metrics.get("prediction_config", {}))
    return m, cfg
