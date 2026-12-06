"""Logging and metrics that CloudWatch understands without extra agents.

- JSON log lines (one object per line) -> CloudWatch Logs Insights can query fields.
- Metrics in CloudWatch Embedded Metric Format (EMF): a log line that CloudWatch
  turns into real metrics automatically when it comes from Lambda / ECS / the
  CloudWatch agent. Locally it is just a log line.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Dict, Optional

NAMESPACE = os.environ.get("NEURODX_METRICS_NAMESPACE", "NeuroDx")
_metrics_log = logging.getLogger("neurodx.metrics")


class JsonFormatter(logging.Formatter):
    RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None)))

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
               "msg": record.getMessage()}
        for k, v in vars(record).items():           # structured extras: log.info("x", extra={...})
            if k not in self.RESERVED and not k.startswith("_"):
                out[k] = v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_logging(level: Optional[str] = None, json_logs: Optional[bool] = None) -> None:
    level = level or os.environ.get("NEURODX_LOG_LEVEL", "INFO")
    if json_logs is None:
        json_logs = os.environ.get("NEURODX_LOG_JSON", "0") in ("1", "true", "True")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else
                         logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def emf(metrics: Dict[str, float], dimensions: Optional[Dict[str, str]] = None,
        units: Optional[Dict[str, str]] = None, properties: Optional[Dict] = None) -> Dict:
    """Build + log one EMF record. Returns the record (handy for tests)."""
    dimensions = dimensions or {}
    units = units or {}
    record = {
        "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": NAMESPACE, "Dimensions": [list(dimensions)] if dimensions else [[]],
            "Metrics": [{"Name": k, "Unit": units.get(k, "None")} for k in metrics]}]},
        **dimensions, **{k: float(v) for k, v in metrics.items()}, **(properties or {}),
    }
    if os.environ.get("NEURODX_METRICS", "1") not in ("0", "false"):
        print(json.dumps(record), flush=True)     # EMF must be a raw JSON line on stdout
    _metrics_log.debug("metrics %s", metrics)
    return record


def session_metrics(session: Dict) -> Dict:
    f = session.get("findings") or {}
    steps = {s["agent"]: s["seconds"] for s in session.get("steps", [])}
    metrics = {"SessionSeconds": sum(steps.values()),
               "SessionFailed": 1.0 if session.get("status") == "failed" else 0.0}
    if f:
        metrics.update(SeizureDetected=1.0 if f.get("seizure_detected") else 0.0,
                       PeakProbability=float(f.get("seizure_probability", 0.0)),
                       Events=float(f.get("n_events", 0)),
                       RejectedWindows=float(f.get("windows_rejected_quality", 0)))
    for agent, sec in steps.items():
        metrics[f"{agent}_seconds"] = sec
    units = {k: "Seconds" for k in metrics if k.endswith("Seconds") or k.endswith("_seconds")}
    units.update(Events="Count", RejectedWindows="Count")
    return emf(metrics, {"Model": str(session.get("model", "unknown"))}, units,
               {"session_id": session.get("session_id"), "status": session.get("status")})
