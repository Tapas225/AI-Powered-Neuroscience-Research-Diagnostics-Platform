"""NeuroDx — AI-powered neuroscience research & diagnostics platform.

Phase 1: EEG preprocessing -> seizure detection -> diagnostic report.
Phase 2: clinical-note NLP + literature retrieval (PubMed / arXiv RAG).
Phase 3: LLM-written narrative + abstract (validated), scalp maps, PDF, interactive views.
Phase 4: clinician feedback -> per-patient adaptive policy; curriculum model selection.
Phase 5: API hardening, S3 storage, async jobs, drift monitoring, Docker/Lambda/SageMaker, dashboard.
Coordinated by an orchestrator agent with persistent session memory.

Research prototype only. Not a medical device; outputs must not be used
for clinical decisions.
"""

__version__ = "0.5.0"
