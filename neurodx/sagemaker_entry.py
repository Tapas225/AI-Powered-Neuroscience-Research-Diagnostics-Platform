"""SageMaker training entry point (script mode).

SageMaker mounts the S3 training channel at SM_CHANNEL_TRAINING (CHB-MIT
layout: chb01/, chb02/ …), runs this script, and uploads SM_MODEL_DIR as
model.tar.gz. Metrics are printed as `key=value` lines so the estimator's
metric_definitions can turn them into CloudWatch metrics.

Run locally the same way:
  SM_MODEL_DIR=/tmp/m python -m neurodx.sagemaker_entry --model rf --source synthetic
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="rf")
    p.add_argument("--source", choices=["chbmit", "synthetic"], default="chbmit")
    p.add_argument("--patients", default="", help="comma list, e.g. chb01,chb02")
    p.add_argument("--test-patients", default="")
    p.add_argument("--max-files", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--background-ratio", type=float, default=10.0)
    a = p.parse_args(argv)

    from .config import PreprocessConfig
    from .models import MODELS
    from .observability import configure_logging
    from .training import train_model

    configure_logging("INFO")
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    out_dir = Path(os.environ.get("SM_OUTPUT_DATA_DIR", model_dir / "output"))
    if a.source == "synthetic":
        from .data import make_synthetic_cohort
        recs = make_synthetic_cohort(n_patients=6, duration_sec=600)
    else:
        from .data.chbmit import load_chbmit
        data = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
        recs = list(load_chbmit(data, patients=[x for x in a.patients.split(",") if x] or None,
                                max_files_per_patient=a.max_files or None))
        if not recs:
            raise SystemExit(f"no CHB-MIT recordings under {data}")
    params = {"epochs": a.epochs} if (MODELS[a.model].family == "deep" and a.epochs) else {}
    model = train_model(a.model, recs, model_dir, PreprocessConfig(),
                        test_patients=[x for x in a.test_patients.split(",") if x] or None,
                        background_ratio=a.background_ratio, **params)
    for k, v in model.metrics["test"].items():
        print(f"test_{k}={v}")                     # picked up by metric_definitions
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(model.metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
