"""Clinically meaningful evaluation.

Window AUROC says little about how a detector behaves on a ward. What matters
is event-level performance on *new patients*:

  sensitivity        share of annotated seizures with ≥1 overlapping detection
  false alarms / h   detections that overlap no seizure, per hour of recording
  latency            detection onset − seizure onset (s), for detected seizures

`lopo_benchmark` holds out each patient in turn (leave-one-patient-out), trains
on the rest, calibrates the decision threshold on an inner validation patient
(never on the test patient), and scores the held-out patient's *full*
recordings at their natural seizure prevalence.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .agents.analysis_agent import detect_spans, smooth
from .agents.data_agent import DataAgent, Segments
from .config import AnalysisConfig, PreprocessConfig
from .data.recording import EEGRecording
from .models import create_model
from .models.base import SeizureModel
from .training import build_dataset

log = logging.getLogger("neurodx.evaluation")

THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


@dataclass
class ScoredRecording:
    recording_id: str
    patient_id: str
    seg: Segments
    proba: np.ndarray
    seizures: List


def _overlaps(a, b):
    return min(a[1], b[1]) > max(a[0], b[0])


def event_counts(seg: Segments, proba: np.ndarray, seizures, threshold: float,
                 cfg: AnalysisConfig) -> Dict:
    raw = np.where(seg.good, proba, 0.0)
    p = smooth(raw, cfg.smoothing_windows)
    spans = detect_spans(seg.starts, p, seg.good, seg.window_sec, threshold,
                         cfg.min_event_sec, cfg.merge_gap_sec)
    det = [(float(seg.starts[i]), float(seg.starts[j] + seg.window_sec)) for i, j in spans]
    hit = [s for s in seizures if any(_overlaps(s, d) for d in det)]
    latency = [min(d[0] for d in det if _overlaps(s, d)) - s[0] for s in hit]
    fa = sum(not any(_overlaps(d, s) for s in seizures) for d in det)
    hours = (seg.starts[-1] + seg.window_sec) / 3600 if len(seg.starts) else 0.0
    return {"seizures": len(seizures), "detected": len(hit), "false_alarms": fa,
            "hours": hours, "latency": latency}


def summarise(counts: Sequence[Dict]) -> Dict:
    sz = sum(c["seizures"] for c in counts)
    det = sum(c["detected"] for c in counts)
    fa = sum(c["false_alarms"] for c in counts)
    hours = sum(c["hours"] for c in counts)
    lat = [x for c in counts for x in c["latency"]]
    return {"seizures": sz, "detected": det,
            "sensitivity": det / sz if sz else float("nan"),
            "false_alarms": fa, "hours": round(hours, 3),
            "fa_per_hour": fa / hours if hours else float("nan"),
            "median_latency_sec": float(np.median(lat)) if lat else float("nan")}


def event_score(summary: Dict, fa_cost_per_hour: float = 0.5) -> float:
    """Single number for threshold choice: sensitivity minus a cost per false
    alarm/hour (default: 2 false alarms per hour cost as much as missing every seizure)."""
    sens = 0.0 if np.isnan(summary["sensitivity"]) else summary["sensitivity"]
    fah = 0.0 if np.isnan(summary["fa_per_hour"]) else summary["fa_per_hour"]
    return sens - fa_cost_per_hour * fah


def score_recordings(model: SeizureModel, recordings: Sequence[EEGRecording],
                     pre: Optional[PreprocessConfig] = None) -> List[ScoredRecording]:
    agent = DataAgent(pre)
    out = []
    for rec in recordings:
        seg = agent.run(rec)
        proba = model.predict_proba(seg.X)
        # keep only what event metrics need; raw windows of hour-long files are large
        seg.X, seg.signal = np.empty((len(seg.starts), 0, 0), np.float32), None
        out.append(ScoredRecording(rec.recording_id, str(rec.meta.get("patient_id", rec.recording_id)),
                                   seg, proba, list(rec.seizures)))
    return out


def calibrate_threshold(scored: Sequence[ScoredRecording], cfg: Optional[AnalysisConfig] = None,
                        thresholds: Sequence[float] = THRESHOLDS,
                        fa_cost_per_hour: float = 0.5) -> Dict:
    cfg = cfg or AnalysisConfig()
    rows = []
    for t in thresholds:
        s = summarise([event_counts(r.seg, r.proba, r.seizures, t, cfg) for r in scored])
        rows.append({"threshold": t, **s, "score": event_score(s, fa_cost_per_hour)})
    best = max(rows, key=lambda r: (r["score"], -abs(r["threshold"] - 0.5)))
    return {"threshold": best["threshold"], "curve": rows}


def window_metrics(scored: Sequence[ScoredRecording]) -> Dict:
    y = np.concatenate([r.seg.y for r in scored])
    p = np.concatenate([r.proba for r in scored])
    if len(np.unique(y)) < 2:
        return {}
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))}


def lopo_benchmark(recordings: Sequence[EEGRecording], models: Sequence[str],
                   params: Optional[Dict[str, Dict]] = None, pre: Optional[PreprocessConfig] = None,
                   cfg: Optional[AnalysisConfig] = None, max_folds: Optional[int] = None,
                   fa_cost_per_hour: float = 0.5) -> Dict:
    pre, cfg, params = pre or PreprocessConfig(), cfg or AnalysisConfig(), params or {}
    by_patient: Dict[str, List[EEGRecording]] = {}
    for r in recordings:
        by_patient.setdefault(str(r.meta.get("patient_id", r.recording_id)), []).append(r)
    patients = sorted(by_patient)
    if len(patients) < 3:
        raise ValueError("LOPO needs ≥3 patients (train, inner validation, test)")
    folds = patients[:max_folds] if max_folds else patients
    # preprocess every recording's training windows once (model-independent), not once per fold
    from .training import WindowDataset
    cache = {id(r): build_dataset([r], pre) for r in recordings}

    def windows(pats):
        parts = [cache[id(r)] for p in pats for r in by_patient[p]]
        return WindowDataset(np.concatenate([d.X for d in parts]), np.concatenate([d.y for d in parts]),
                             np.concatenate([d.groups for d in parts]))
    results: Dict[str, Dict] = {}
    for name in models:
        per_fold, all_scored, t0 = [], [], time.perf_counter()
        for test_p in folds:
            train_ps = [p for p in patients if p != test_p]
            val_p = train_ps[(patients.index(test_p)) % len(train_ps)]
            inner = [p for p in train_ps if p != val_p]
            # 1) inner model -> calibrate threshold on the validation patient
            ds_inner = windows(inner)
            m_inner = create_model(name, sfreq=pre.target_sfreq, **params.get(name, {})).fit(ds_inner.X, ds_inner.y)
            cal = calibrate_threshold(score_recordings(m_inner, by_patient[val_p], pre), cfg,
                                      fa_cost_per_hour=fa_cost_per_hour)
            # 2) final model on all training patients -> evaluate held-out patient
            ds = windows(train_ps)
            model = create_model(name, sfreq=pre.target_sfreq, **params.get(name, {})).fit(ds.X, ds.y)
            scored = score_recordings(model, by_patient[test_p], pre)
            all_scored += scored
            fold = {"test_patient": test_p, "val_patient": val_p, "threshold": cal["threshold"],
                    "default": summarise([event_counts(r.seg, r.proba, r.seizures, cfg.threshold, cfg) for r in scored]),
                    "calibrated": summarise([event_counts(r.seg, r.proba, r.seizures, cal["threshold"], cfg) for r in scored]),
                    **window_metrics(scored)}
            per_fold.append(fold)
            log.info("%s fold %s: thr %.2f sens %.2f fa/h %.2f", name, test_p, cal["threshold"],
                     fold["calibrated"]["sensitivity"], fold["calibrated"]["fa_per_hour"])

        def pooled(key):
            s = summarise([dict(seizures=f[key]["seizures"], detected=f[key]["detected"],
                                false_alarms=f[key]["false_alarms"], hours=f[key]["hours"],
                                latency=[f[key]["median_latency_sec"]] if f[key]["detected"] else [])
                           for f in per_fold])
            return s
        results[name] = {"folds": per_fold, "pooled_default": pooled("default"),
                         "pooled_calibrated": pooled("calibrated"),
                         "window": window_metrics(all_scored),
                         "seconds": round(time.perf_counter() - t0, 1)}
    ranking = sorted(results, key=lambda n: -event_score(results[n]["pooled_calibrated"], fa_cost_per_hour))
    return {"protocol": "leave-one-patient-out; threshold calibrated on an inner validation patient",
            "patients": patients, "folds": len(folds), "fa_cost_per_hour": fa_cost_per_hour,
            "ranking": ranking, "models": results}


def benchmark_table(rep: Dict) -> str:
    """Markdown leaderboard."""
    lines = ["| model | sensitivity | false alarms / h | median latency (s) | window AUROC | sens @0.5 | FA/h @0.5 |",
             "|---|---|---|---|---|---|---|"]
    for n in rep["ranking"]:
        r = rep["models"][n]
        c, d = r["pooled_calibrated"], r["pooled_default"]
        lines.append(f"| {n} | {c['sensitivity']:.2f} ({c['detected']}/{c['seizures']}) | {c['fa_per_hour']:.2f} | "
                     f"{c['median_latency_sec']:.1f} | {r['window'].get('auroc', float('nan')):.3f} | "
                     f"{d['sensitivity']:.2f} | {d['fa_per_hour']:.2f} |")
    return "\n".join(lines)


def lopo_benchmark_cached(cached: Sequence, models: Sequence[str], params: Optional[Dict[str, Dict]] = None,
                          cfg: Optional[AnalysisConfig] = None, max_folds: Optional[int] = None,
                          fa_cost_per_hour: float = 0.5, checkpoint: Optional[str] = None) -> Dict:
    """Same protocol as `lopo_benchmark`, for classical models on a feature cache
    (`neurodx.feature_cache.build_cache`): features are computed once per recording,
    so the cost of each fold is model fitting and prediction only.
    `checkpoint`: JSON file of finished folds; a re-run resumes where it stopped."""
    import json
    from pathlib import Path as _P
    done: Dict[str, Dict] = {}
    if checkpoint and _P(checkpoint).exists():
        done = json.loads(_P(checkpoint).read_text())
    cfg, params = cfg or AnalysisConfig(), params or {}
    for m in models:
        if create_model(m).family != "classical":
            raise ValueError(f"{m} is not a classical model; use lopo_benchmark")
    by_p: Dict[str, List] = {}
    for c in cached:
        by_p.setdefault(c.patient_id, []).append(c)
    patients = sorted(by_p)
    if len(patients) < 3:
        raise ValueError("LOPO needs ≥3 patients")
    folds = patients[:max_folds] if max_folds else patients

    def train_xy(pats):
        F = np.concatenate([c.features[c.train_idx] for p in pats for c in by_p[p]])
        y = np.concatenate([c.y[c.train_idx] for p in pats for c in by_p[p]])
        return F, y

    def score(model, pats):
        return [ScoredRecording(c.recording_id, c.patient_id, c.segments(),
                                model.predict_proba_features(c.features), c.seizures)
                for p in pats for c in by_p[p]]

    results: Dict[str, Dict] = {}
    for name in models:
        per_fold, all_scored, t0 = [], [], time.perf_counter()
        for test_p in folds:
            key = f"{name}|{test_p}"
            if key in done:
                per_fold.append(done[key]["fold"])
                continue
            train_ps = [p for p in patients if p != test_p]
            val_p = train_ps[patients.index(test_p) % len(train_ps)]
            m_inner = create_model(name, **params.get(name, {})).fit_features(*train_xy([p for p in train_ps if p != val_p]))
            cal = calibrate_threshold(score(m_inner, [val_p]), cfg, fa_cost_per_hour=fa_cost_per_hour)
            model = create_model(name, **params.get(name, {})).fit_features(*train_xy(train_ps))
            scored = score(model, [test_p])
            all_scored += scored
            fold = {"test_patient": test_p, "val_patient": val_p, "threshold": cal["threshold"],
                    "default": summarise([event_counts(r.seg, r.proba, r.seizures, cfg.threshold, cfg) for r in scored]),
                    "calibrated": summarise([event_counts(r.seg, r.proba, r.seizures, cal["threshold"], cfg) for r in scored]),
                    **window_metrics(scored)}
            per_fold.append(fold)
            log.info("%s fold %s: thr %.2f sens %.2f fa/h %.2f", name, test_p, cal["threshold"],
                     fold["calibrated"]["sensitivity"], fold["calibrated"]["fa_per_hour"])
            if checkpoint:
                done[key] = {"fold": fold,
                             "y": np.concatenate([r.seg.y for r in scored]).astype(int).tolist(),
                             "p": np.round(np.concatenate([r.proba for r in scored]), 4).tolist()}
                tmp = _P(checkpoint).with_suffix(".tmp")
                tmp.write_text(json.dumps(done, default=float))
                tmp.replace(checkpoint)

        def pooled(key):
            return summarise([dict(seizures=f[key]["seizures"], detected=f[key]["detected"],
                                   false_alarms=f[key]["false_alarms"], hours=f[key]["hours"],
                                   latency=[f[key]["median_latency_sec"]] if f[key]["detected"] else [])
                              for f in per_fold])
        if checkpoint:       # window metrics over every fold, including resumed ones
            ys = np.concatenate([np.array(done[f"{name}|{p}"]["y"]) for p in folds])
            ps = np.concatenate([np.array(done[f"{name}|{p}"]["p"]) for p in folds])
            window = ({"auroc": float(roc_auc_score(ys, ps)), "auprc": float(average_precision_score(ys, ps))}
                      if len(np.unique(ys)) == 2 else {})
        else:
            window = window_metrics(all_scored)
        results[name] = {"folds": per_fold, "pooled_default": pooled("default"),
                         "pooled_calibrated": pooled("calibrated"), "window": window,
                         "seconds": round(time.perf_counter() - t0, 1)}
    ranking = sorted(results, key=lambda n: -event_score(results[n]["pooled_calibrated"], fa_cost_per_hour))
    return {"protocol": "leave-one-patient-out; threshold calibrated on an inner validation patient; feature cache",
            "patients": patients, "folds": len(folds), "fa_cost_per_hour": fa_cost_per_hour,
            "ranking": ranking, "models": results}
