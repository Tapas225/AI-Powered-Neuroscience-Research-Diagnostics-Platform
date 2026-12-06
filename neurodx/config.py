"""Central configuration. Every value can be overridden with an env var."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# The 18 bipolar channels present in (almost) every CHB-MIT recording.
CHBMIT_CHANNELS: List[str] = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return type(default)(raw) if default is not None else raw


@dataclass
class PreprocessConfig:
    target_sfreq: float = 256.0          # CHB-MIT native rate
    l_freq: float = 0.5                  # band-pass low cut (Hz)
    h_freq: float = 40.0                 # band-pass high cut (Hz)
    line_freq: Optional[float] = 60.0    # notch; 50 in EU, None to disable
    window_sec: float = 4.0
    step_sec: float = 2.0
    clip_z: float = 20.0                 # clip robust z-scores
    preictal_sec: float = 1800.0         # window before onset labelled pre-ictal (30 min)
    channels: List[str] = field(default_factory=lambda: list(CHBMIT_CHANNELS))


@dataclass
class AnalysisConfig:
    threshold: float = 0.5               # window probability -> positive
    smoothing_windows: int = 3           # moving average over windows
    min_event_sec: float = 8.0           # drop events shorter than this
    merge_gap_sec: float = 4.0           # merge events closer than this


@dataclass
class Settings:
    model_dir: Path = Path(_env("NEURODX_MODEL_DIR", "artifacts/models"))
    model_name: str = _env("NEURODX_MODEL", "rf")
    report_dir: Path = Path(_env("NEURODX_REPORT_DIR", "artifacts/reports"))
    memory_backend: str = _env("NEURODX_MEMORY", "local")      # local | dynamodb
    memory_dir: Path = Path(_env("NEURODX_MEMORY_DIR", "artifacts/sessions"))
    dynamodb_table: str = _env("NEURODX_DYNAMODB_TABLE", "PatientSessions")
    aws_region: str = _env("AWS_REGION", "us-east-1")
    # --- Phase 2: NLP + knowledge ---------------------------------------
    nlp_backend: str = _env("NEURODX_NLP_BACKEND", "lexicon")          # lexicon | transformer
    ner_model: str = _env("NEURODX_NER_MODEL", "d4data/biomedical-ner-all")
    # comma-separated: pubmed, arxiv, local ("" disables literature search)
    literature_sources: str = _env("NEURODX_LIT_SOURCES", "pubmed")
    literature_corpus: str = _env("NEURODX_LIT_CORPUS", "")           # JSONL for "local"
    literature_cache: Path = Path(_env("NEURODX_LIT_CACHE", "artifacts/literature_cache"))
    embedder: str = _env("NEURODX_EMBEDDER", "tfidf")     # tfidf | sentence-transformer | bedrock
    embedder_model: str = _env("NEURODX_EMBEDDER_MODEL", "")
    ncbi_email: str = _env("NCBI_EMAIL", "")
    ncbi_api_key: str = _env("NCBI_API_KEY", "")
    # --- Phase 3: generative reports ------------------------------------
    llm_provider: str = _env("NEURODX_LLM", "template")       # template | anthropic | bedrock
    llm_model: str = _env("NEURODX_LLM_MODEL", "")             # e.g. claude-sonnet-5-5
    bedrock_model_id: str = _env("NEURODX_BEDROCK_MODEL_ID", "")
    pdf_reports: bool = _env("NEURODX_PDF", "1") not in ("0", "false", "False")
    # --- Phase 4: feedback-driven adaptation ----------------------------
    adaptive: bool = _env("NEURODX_ADAPTIVE", "1") not in ("0", "false", "False")
    policy_mode: str = _env("NEURODX_POLICY_MODE", "greedy")             # greedy | thompson
    policy_models: str = _env("NEURODX_POLICY_MODELS", "")  # comma list; "" = all trained models
    policy_path: Path = Path(_env("NEURODX_POLICY_PATH", "artifacts/policy.json"))
    feedback_path: Path = Path(_env("NEURODX_FEEDBACK_PATH", "artifacts/feedback.jsonl"))
    reward_fp_weight: float = float(_env("NEURODX_REWARD_FP", "1.0"))    # cost of a false alarm
    reward_fn_weight: float = float(_env("NEURODX_REWARD_FN", "2.0"))    # cost of a missed seizure
    policy_backend: str = _env("NEURODX_POLICY_BACKEND", "file")         # file | dynamodb
    policy_table: str = _env("NEURODX_POLICY_TABLE", "NeuroDxPolicy")
    use_calibrated_threshold: bool = _env("NEURODX_USE_CALIBRATED", "1") not in ("0", "false", "False")
    # --- seizure prediction -------------------------------------------------
    prediction: bool = _env("NEURODX_PREDICTION", "1") not in ("0", "false", "False")
    prediction_model: str = _env("NEURODX_PREDICTION_MODEL", "rf")    # under <model_dir>/prediction/
    # --- Phase 5: MLOps ----------------------------------------------------
    s3_bucket: str = _env("NEURODX_S3_BUCKET", "")        # set -> raw data + reports go to S3
    s3_prefix: str = _env("NEURODX_S3_PREFIX", "")
    monitoring: bool = _env("NEURODX_MONITORING", "1") not in ("0", "false", "False")
    monitoring_dir: Path = Path(_env("NEURODX_MONITORING_DIR", "artifacts/monitoring"))
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)


def get_settings() -> Settings:
    return Settings()
