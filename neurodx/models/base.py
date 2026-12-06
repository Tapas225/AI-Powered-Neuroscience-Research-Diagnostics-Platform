"""Common interface for every seizure detector (classical or deep)."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import numpy as np


class SeizureModel(ABC):
    """Windows in, per-window seizure probability out.

    X: (n_windows, n_channels, n_samples) robust-z EEG from the Data Agent.
    """

    name: str = "base"
    family: str = "base"   # "classical" | "deep"

    def __init__(self, sfreq: float = 256.0, **params):
        self.sfreq = sfreq
        self.params: Dict[str, Any] = params
        self.metrics: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SeizureModel": ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def _save_weights(self, path: Path) -> None: ...

    @abstractmethod
    def _load_weights(self, path: Path) -> None: ...

    def save(self, directory: Path) -> Path:
        from datetime import datetime, timezone

        from .. import __version__

        directory = Path(directory) / self.name
        directory.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        self.metrics.setdefault("version", f"{self.name}-{now:%Y%m%d%H%M%S}")
        self.metrics.setdefault("trained_at", now.isoformat())
        self.metrics.setdefault("neurodx_version", __version__)
        meta = {"name": self.name, "family": self.family, "sfreq": self.sfreq,
                "params": self.params, "metrics": self.metrics,
                "version": self.metrics["version"]}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        self._save_weights(directory)
        return directory
