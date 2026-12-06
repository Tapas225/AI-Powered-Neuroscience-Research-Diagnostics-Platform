"""AWS Lambda entry points (container image).

handler – API Gateway (HTTP API) -> FastAPI via Mangum
worker  – asynchronous analysis jobs queued by POST /jobs

Lambda only allows writes under /tmp, so working dirs default there; durable
state lives in DynamoDB (sessions) and S3 (raw data, reports, policy,
monitoring samples). Models are baked into the image at /opt/neurodx/models,
or pulled at cold start from NEURODX_MODEL_S3_URI (s3://bucket/prefix/).
"""
from __future__ import annotations

import os

for var, default in [("NEURODX_REPORT_DIR", "/tmp/neurodx/reports"),
                     ("NEURODX_MEMORY", "dynamodb"),
                     ("NEURODX_MEMORY_DIR", "/tmp/neurodx/sessions"),
                     ("NEURODX_POLICY_PATH", "/tmp/neurodx/state/policy.json"),
                     ("NEURODX_FEEDBACK_PATH", "/tmp/neurodx/state/feedback.jsonl"),
                     ("NEURODX_MONITORING_DIR", "/tmp/neurodx/monitoring"),
                     ("NEURODX_LIT_CACHE", "/tmp/neurodx/literature_cache"),
                     ("NEURODX_MODEL_DIR", "/opt/neurodx/models"),
                     ("MPLCONFIGDIR", "/tmp/matplotlib"),
                     ("NEURODX_LOG_JSON", "1")]:
    os.environ.setdefault(var, default)


def _fetch_models() -> None:
    uri = os.environ.get("NEURODX_MODEL_S3_URI")
    if not uri:
        return
    import boto3
    bucket, _, prefix = uri[5:].partition("/")
    target = "/tmp/neurodx/models"
    s3 = boto3.client("s3")
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):].lstrip("/")
            if rel:
                dest = os.path.join(target, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                s3.download_file(bucket, obj["Key"], dest)
    os.environ["NEURODX_MODEL_DIR"] = target


_fetch_models()

from mangum import Mangum  # noqa: E402

from ..observability import configure_logging  # noqa: E402
from . import app as api  # noqa: E402

configure_logging()
handler = Mangum(api.app, lifespan="off")


def worker(event, context=None):
    """Invoked asynchronously by POST /jobs with {"session_id", "job"}."""
    api.run_job(event["session_id"], event["job"])
    s = api.get_orchestrator().memory.get(event["session_id"]) or {}
    return {"session_id": event["session_id"], "status": s.get("status")}


def drift(event=None, context=None):
    """Scheduled daily: drift report -> CloudWatch EMF metrics (MaxPSI, FeedbackScore)."""
    from ..monitoring import MonitoringStore, drift_report, emit_drift_metrics

    orch = api.get_orchestrator()
    st = orch.settings
    rep = drift_report(st.model_dir / orch.model.name / "reference_profile.npz",
                       MonitoringStore(st.monitoring_dir), orch.model.name, 100,
                       orch.policy.history if orch.policy else None)
    emit_drift_metrics(rep)
    return {k: rep.get(k) for k in ("status", "max_psi", "sessions", "message")}
