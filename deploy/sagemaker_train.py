"""Launch a SageMaker training job for a NeuroDx model.

  pip install sagemaker
  python deploy/sagemaker_train.py --role arn:aws:iam::123456789012:role/SageMakerRole \
      --data s3://my-bucket/chbmit/ --model cnn --instance ml.g5.xlarge --epochs 20

The trained model lands in S3 as model.tar.gz; extract it into the API's model
dir (or point NEURODX_MODEL_S3_URI at an extracted copy). Held-out metrics are
visible in the SageMaker console and CloudWatch.
"""
from __future__ import annotations

import argparse
from pathlib import Path

METRICS = ["auroc", "auprc", "sensitivity", "specificity", "precision", "f1", "accuracy"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True)
    p.add_argument("--data", required=True, help="s3:// prefix with the CHB-MIT folders")
    p.add_argument("--model", default="rf", choices=["rf", "svm", "cnn", "lstm", "rnn"])
    p.add_argument("--instance", default="ml.m5.2xlarge")
    p.add_argument("--patients", default="")
    p.add_argument("--test-patients", default="")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--spot", action="store_true", help="managed spot training (cheaper)")
    a = p.parse_args()

    from sagemaker.pytorch import PyTorch

    root = Path(__file__).resolve().parents[1]
    est = PyTorch(
        entry_point="neurodx/sagemaker_entry.py",
        source_dir=str(root),
        dependencies=[],
        role=a.role,
        framework_version="2.3",
        py_version="py311",
        instance_type=a.instance,
        instance_count=1,
        hyperparameters={"model": a.model, "source": "chbmit", "patients": a.patients,
                         "test-patients": a.test_patients, "epochs": a.epochs},
        metric_definitions=[{"Name": f"test:{m}", "Regex": rf"test_{m}=([0-9.]+)"} for m in METRICS],
        use_spot_instances=a.spot,
        max_wait=36000 if a.spot else None,
        max_run=36000,
        base_job_name=f"neurodx-{a.model}",
    )
    est.fit({"training": a.data})
    print("model artifact:", est.model_data)


if __name__ == "__main__":
    main()
