"""Curriculum optimiser: which model/config should a *new* dataset use?

Successive halving (the bandit at the core of Hyperband): every candidate
config is an arm; each round trains the surviving arms on a growing share of
the training windows (the "curriculum": cheap small budgets first), scores
them on held-out patients, and keeps the best 1/eta. Compute goes to promising
configs instead of fully training everything.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import create_model
from .training import WindowDataset, evaluate, patient_split

log = logging.getLogger("neurodx.curriculum")

DEFAULT_CANDIDATES: List[Tuple[str, Dict]] = [
    ("rf", {"n_estimators": 150, "min_samples_leaf": 1}),
    ("rf", {"n_estimators": 300, "min_samples_leaf": 4}),
    ("svm", {"C": 0.5}),
    ("svm", {"C": 4.0}),
    ("cnn", {"epochs": 8}),
    ("lstm", {"epochs": 8}),
    ("rnn", {"epochs": 8}),
]


@dataclass
class Trial:
    name: str
    params: Dict
    budget: float
    round: int
    score: float
    metrics: Dict
    seconds: float

    def label(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({p})"


def _subsample(ds: WindowDataset, frac: float, rng) -> WindowDataset:
    if frac >= 1.0:
        return ds
    idx = []
    for cls in (0, 1):                       # stratified: keep class balance
        c = np.flatnonzero(ds.y == cls)
        if len(c):
            idx.append(rng.choice(c, max(1, int(round(len(c) * frac))), replace=False))
    idx = np.sort(np.concatenate(idx))
    return WindowDataset(ds.X[idx], ds.y[idx], ds.groups[idx])


def successive_halving(ds: WindowDataset, candidates: Sequence[Tuple[str, Dict]] = DEFAULT_CANDIDATES,
                       budgets: Sequence[float] = (0.25, 0.5, 1.0), eta: int = 2,
                       val_patients: Optional[Sequence[str]] = None, sfreq: float = 256.0,
                       seed: int = 0, metric: str = "auroc") -> Dict:
    rng = np.random.default_rng(seed)
    train, val = patient_split(ds, val_patients, seed=seed)
    if len(np.unique(val.y)) < 2:
        raise ValueError("validation patients need both seizure and non-seizure windows")
    alive = list(range(len(candidates)))
    trials: List[Trial] = []
    for r, budget in enumerate(budgets):
        sub = _subsample(train, budget, rng)
        round_trials = []
        for i in alive:
            name, params = candidates[i]
            t0 = time.perf_counter()
            model = create_model(name, sfreq=sfreq, **params).fit(sub.X, sub.y)
            m = evaluate(val.y, model.predict_proba(val.X))
            score = m.get(metric, float("nan"))
            tr = Trial(name, dict(params), budget, r, float(score), m, round(time.perf_counter() - t0, 2))
            trials.append(tr)
            round_trials.append((i, tr))
            log.info("round %d budget %.0f%% %s -> %s=%.4f", r, budget * 100, tr.label(), metric, score)
        if r < len(budgets) - 1:
            keep = max(1, math.ceil(len(alive) / eta))
            ranked = sorted(round_trials, key=lambda it: (-np.nan_to_num(it[1].score, nan=-1),
                                                          -it[1].metrics.get("auprc", 0)))
            alive = [i for i, _ in ranked[:keep]]
    final = [t for t in trials if t.round == len(budgets) - 1]
    best = max(final, key=lambda t: (np.nan_to_num(t.score, nan=-1), t.metrics.get("auprc", 0)))
    spent = sum(t.budget for t in trials)      # in units of "one full-data training run"
    return {
        "best": {"name": best.name, "params": best.params, "score": best.score, "metrics": best.metrics},
        "metric": metric,
        "validation_patients": sorted(map(str, set(val.groups))),
        "leaderboard": [{"config": t.label(), "round": t.round, "budget": t.budget,
                         "score": round(t.score, 4), "seconds": t.seconds} for t in
                        sorted(trials, key=lambda t: (-t.round, -np.nan_to_num(t.score, nan=-1)))],
        # vs. training every candidate once on all data
        "compute_vs_full_search": round(spent / len(candidates), 3),
    }
