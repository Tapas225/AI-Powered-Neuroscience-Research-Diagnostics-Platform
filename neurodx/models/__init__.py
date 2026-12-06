"""Model registry: name -> class, plus save/load helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Type

from .base import SeizureModel
from .classical import RandomForestModel, SVMModel
from .deep import CNNModel, EEGNetModel, LSTMModel, RNNModel

MODELS: Dict[str, Type[SeizureModel]] = {
    cls.name: cls for cls in (RandomForestModel, SVMModel, CNNModel, LSTMModel, RNNModel, EEGNetModel)
}


def create_model(name: str, sfreq: float = 256.0, **params) -> SeizureModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODELS)}")
    return MODELS[name](sfreq=sfreq, **params)


def load_model(model_dir, name: str) -> SeizureModel:
    path = Path(model_dir) / name
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No trained '{name}' model in {path}. Train one with: neurodx train --model {name}"
        )
    meta = json.loads(meta_path.read_text())
    model = MODELS[meta["name"]](sfreq=meta["sfreq"], **meta.get("params", {}))
    model._load_weights(path)
    model.metrics = meta.get("metrics", {})
    return model


__all__ = ["MODELS", "SeizureModel", "create_model", "load_model"]
