"""Patient-specific seizure prediction with leave-one-seizure-out evaluation.

CHB-MIT files of one patient are near-continuous (gaps are usually seconds), and
each chbNN-summary.txt gives every file's wall-clock start/end. We rebuild the
patient's timeline so pre-ictal periods can span file boundaries, which lets us
use the standard SPH = 5 min / SOP = 30 min.

Protocol (per patient):
  * leading seizures: seizures preceded by ≥ `lead_gap_sec` without another
    seizure (later seizures in a cluster are not predicted separately)
  * labels: pre-ictal = windows ending in [onset − SPH − SOP, onset − SPH] of a
    leading seizure; inter-ictal = windows ≥ `interictal_gap_sec` from every seizure
  * K folds = K leading seizures. Inter-ictal time is cut into K contiguous
    chunks. Fold k tests on seizure k's pre-ictal stream and inter-ictal chunk k;
    it trains on all other pre-ictal and inter-ictal windows.
  * alarms: causal moving-average risk, threshold, one-SOP refractory period.
    Sensitivity = leading seizures with a correct alarm; FPR = false alarms per
    inter-ictal hour; compared with a Poisson random predictor at the same rate
    (Schelter et al., 2006) via a one-sided binomial test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from .models import create_model
from .prediction import PredictionConfig, chance_sensitivity

_TIME = re.compile(r"(\d+):(\d+):(\d+)")


def parse_file_times(summary_text: str) -> Dict[str, Tuple[float, float]]:
    """file name -> (start, end) in seconds on a continuous patient clock.
    Handles midnight roll-over and CHB-MIT's occasional 24+ hour stamps."""
    out: Dict[str, Tuple[float, float]] = {}
    current, start, day, last = None, None, 0, -1.0
    for line in summary_text.splitlines():
        m = re.search(r"File Name:\s*(\S+\.edf)", line, re.I)
        if m:
            current, start = m.group(1), None
            continue
        for key in ("File Start Time", "File End Time"):
            if current and line.strip().lower().startswith(key.lower()):
                t = _TIME.search(line)
                if not t:
                    continue
                h, mi, se = map(int, t.groups())
                sec = h * 3600 + mi * 60 + se + day * 86400
                if key == "File Start Time":
                    if sec < last - 1:            # wrapped past midnight
                        day += 1
                        sec += 86400
                    start = sec
                else:
                    if start is not None and sec < start:
                        sec += 86400
                    out[current] = (float(start), float(sec))
                    last = sec
    return out


@dataclass
class Timeline:
    patient_id: str
    t: np.ndarray            # absolute window end time (s)
    features: np.ndarray
    good: np.ndarray
    ictal: np.ndarray
    seizures: List[Tuple[float, float]]     # absolute


def build_timeline(cached: Sequence, summary_path: Path) -> Timeline:
    times = parse_file_times(Path(summary_path).read_text(errors="ignore"))
    t, F, good, ictal, sz = [], [], [], [], []
    for c in cached:
        fname = f"{c.recording_id}.edf"
        if fname not in times:
            continue
        t0 = times[fname][0]
        t.append(t0 + c.starts + c.window_sec)
        F.append(c.features)
        good.append(c.good)
        ictal.append(c.y == 1)
        sz += [(t0 + a, t0 + b) for a, b in c.seizures]
    order = np.argsort(np.concatenate(t))
    return Timeline(cached[0].patient_id, np.concatenate(t)[order], np.concatenate(F)[order],
                    np.concatenate(good)[order], np.concatenate(ictal)[order], sorted(sz))


def _risk_alarms(t: np.ndarray, p: np.ndarray, cfg: PredictionConfig, step: float = 2.0):
    """Causal moving average over the last `smoothing_sec` (by time, so gaps
    between files don't smear), threshold, refractory one SOP."""
    k = max(1, int(round(cfg.smoothing_sec / step)))
    c = np.cumsum(np.insert(p, 0, 0.0))
    idx = np.arange(1, len(p) + 1)
    lo = np.maximum(0, idx - k)
    risk = (c[idx] - c[lo]) / (idx - lo)
    alarms, ready = [], -np.inf
    for ti, r in zip(t, risk):
        if r >= cfg.threshold and ti >= ready:
            alarms.append(float(ti))
            ready = ti + cfg.sop_sec
    return risk, alarms


def patient_lso(tl: Timeline, cfg: PredictionConfig, model: str = "rf", lead_gap_sec: float = 3600.0,
                interictal_gap_sec: float = 3600.0, model_params: Optional[Dict] = None,
                max_interictal_ratio: float = 3.0, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    onsets = [s[0] for s in tl.seizures]
    leading = [s for i, s in enumerate(tl.seizures) if i == 0 or s[0] - tl.seizures[i - 1][1] >= lead_gap_sec]
    # labels
    pre_of = np.full(len(tl.t), -1)
    for k, (on, _) in enumerate(leading):
        m = (tl.t > on - cfg.sph_sec - cfg.sop_sec) & (tl.t <= on - cfg.sph_sec) & tl.good
        pre_of[m] = k
    dist = np.full(len(tl.t), np.inf)
    for on, off in tl.seizures:
        dist = np.minimum(dist, np.where(tl.t < on, on - tl.t, np.where(tl.t > off, tl.t - off, 0.0)))
    inter = (dist >= interictal_gap_sec) & tl.good & (pre_of < 0)
    usable = [k for k in range(len(leading)) if (pre_of == k).sum() >= 0.5 * cfg.sop_sec / 2.0]
    if len(usable) < 2 or inter.sum() == 0:
        return {"patient": tl.patient_id, "status": "insufficient data",
                "leading_seizures": len(leading), "usable_seizures": len(usable),
                "interictal_hours": round(float(inter.sum()) * 2 / 3600, 2)}
    inter_idx = np.flatnonzero(inter)
    chunks = np.array_split(inter_idx, len(usable))         # contiguous in time
    folds, all_y, all_p = [], [], []
    for f, k in enumerate(usable):
        test_inter = chunks[f]
        train_pre = np.flatnonzero((pre_of >= 0) & (pre_of != k))
        train_inter = np.concatenate([c for j, c in enumerate(chunks) if j != f])
        if len(train_inter) > max_interictal_ratio * len(train_pre):
            train_inter = rng.choice(train_inter, int(max_interictal_ratio * len(train_pre)), replace=False)
        tr = np.concatenate([train_pre, train_inter])
        y = np.concatenate([np.ones(len(train_pre)), np.zeros(len(train_inter))]).astype(int)
        m = create_model(model, **(model_params or {})).fit_features(tl.features[tr], y)
        # stream 1: the run-up to seizure k (pre-ictal plus 30 min before it), causal
        on = leading[k][0]
        s1 = np.flatnonzero((tl.t > on - cfg.sph_sec - 2 * cfg.sop_sec) & (tl.t < on) & tl.good)
        p1 = m.predict_proba_features(tl.features[s1])
        _, alarms1 = _risk_alarms(tl.t[s1], p1, cfg)
        hit = any(on - cfg.sph_sec - cfg.sop_sec <= a <= on - cfg.sph_sec for a in alarms1)
        warn = [on - a for a in alarms1 if on - cfg.sph_sec - cfg.sop_sec <= a <= on - cfg.sph_sec]
        # stream 2: inter-ictal chunk k (contiguous runs)
        p2 = m.predict_proba_features(tl.features[test_inter])
        _, alarms2 = _risk_alarms(tl.t[test_inter], p2, cfg)
        hours = len(test_inter) * 2.0 / 3600
        pre_k = pre_of[s1] == k
        all_y.append(np.concatenate([pre_k.astype(int)[pre_k], np.zeros(len(test_inter), int)]))
        all_p.append(np.concatenate([p1[pre_k], p2]))
        folds.append({"seizure_onset_h": round(on / 3600, 2), "predicted": bool(hit),
                      "warning_sec": round(max(warn), 0) if warn else None,
                      "false_alarms": len(alarms2), "interictal_hours": round(hours, 2)})
    n = len(folds)
    pred = sum(f["predicted"] for f in folds)
    fa = sum(f["false_alarms"] for f in folds)
    hours = sum(f["interictal_hours"] for f in folds)
    fpr = fa / hours if hours else float("nan")
    p_chance = chance_sensitivity(fpr, cfg.sop_sec)
    y, p = np.concatenate(all_y), np.concatenate(all_p)
    return {"patient": tl.patient_id, "status": "ok", "model": model, "config": cfg.to_dict(),
            "seizures_total": len(tl.seizures), "leading_seizures": len(leading), "evaluated_seizures": n,
            "predicted": pred, "sensitivity": pred / n, "false_alarms": fa, "interictal_hours": round(hours, 2),
            "fpr_per_hour": fpr, "chance_sensitivity": p_chance,
            "p_value_vs_chance": float(stats.binomtest(pred, n, max(min(p_chance, 1.0), 1e-9),
                                                       alternative="greater").pvalue),
            "window_auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
            "folds": folds}
