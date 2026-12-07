"""Classical-ML baselines: feature extraction + SVM / Random Forest."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..features import FEATURE_VERSION, extract_features
from .base import SeizureModel


class _FeatureModel(SeizureModel):
    family = "classical"

    def _make_estimator(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def __init__(self, sfreq: float = 256.0, **params):
        super().__init__(sfreq, **params)
        self.pipeline: Pipeline = self._make_estimator()

    def features(self, X: np.ndarray) -> np.ndarray:
        return extract_features(X, self.sfreq)

    def fit(self, X, y):
        return self.fit_features(self.features(X), y)

    def predict_proba(self, X):
        return self.predict_proba_features(self.features(X))

    # precomputed-feature path (benchmarks cache features once per recording)
    def fit_features(self, F, y):
        self.pipeline.fit(F, y)
        return self

    def predict_proba_features(self, F):
        return self.pipeline.predict_proba(F)[:, 1]

    def _save_weights(self, path: Path):
        joblib.dump(self.pipeline, path / "model.joblib")
        (path / "feature_version").write_text(str(FEATURE_VERSION))

    def _load_weights(self, path: Path):
        fv = path / "feature_version"
        saved = int(fv.read_text()) if fv.exists() else 1
        if saved != FEATURE_VERSION:
            raise RuntimeError(
                f"Model in {path} was trained with feature set v{saved}, but this version of "
                f"neurodx uses v{FEATURE_VERSION}. Retrain it: neurodx train --model {self.name}")
        self.pipeline = joblib.load(path / "model.joblib")


class RandomForestModel(_FeatureModel):
    name = "rf"

    def _make_estimator(self):
        p = {"n_estimators": 300, "min_samples_leaf": 2, "class_weight": "balanced_subsample",
             "n_jobs": -1, "random_state": 0, **self.params}
        return Pipeline([("clf", RandomForestClassifier(**p))])


class SVMModel(_FeatureModel):
    name = "svm"

    def _make_estimator(self):
        p = {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": "balanced",
             "random_state": 0, **self.params}
        # Platt-calibrated probabilities (replaces deprecated SVC(probability=True))
        clf = CalibratedClassifierCV(SVC(**p), method="sigmoid", cv=3, ensemble=False)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
