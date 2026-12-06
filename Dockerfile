# NeuroDx API + dashboard (ECS Fargate / any container host)
#   docker build -t neurodx .
#   docker run -p 8000:8000 -v $PWD/artifacts:/data neurodx

# ---- 1. build the React dashboard -------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build                      # -> /web/dist

# ---- 2. python runtime -------------------------------------------------------
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NEURODX_MODEL_DIR=/data/models NEURODX_REPORT_DIR=/data/reports \
    NEURODX_MEMORY_DIR=/data/sessions NEURODX_POLICY_PATH=/data/policy.json \
    NEURODX_FEEDBACK_PATH=/data/feedback.jsonl NEURODX_MONITORING_DIR=/data/monitoring \
    NEURODX_LIT_CACHE=/data/literature_cache NEURODX_LOG_JSON=1
WORKDIR /app

# CPU-only PyTorch keeps the image ~1 GB smaller than the default CUDA wheel
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0"
COPY pyproject.toml README.md LICENSE ./
COPY neurodx/ neurodx/
COPY --from=web /web/dist neurodx/api/static/
RUN pip install ".[aws,llm,auth]" && useradd --create-home --uid 10001 neurodx \
    && mkdir -p /data && chown neurodx /data
USER neurodx
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "neurodx.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
