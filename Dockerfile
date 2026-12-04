# syntax=docker/dockerfile:1.7
#
# Vale Mart API (+ web app at /). Two stages:
#   builder  resolves and installs the locked dependencies with uv (no compilers needed:
#            every dependency ships wheels)
#   runtime  python slim + the virtualenv + the application code, non-root
#
# PyTorch flavour, chosen at build time:
#   docker build --build-arg TORCH=cpu -t valemart:cpu .
#   docker build --build-arg TORCH=gpu -t valemart:gpu .
# The gpu build uses the CUDA 12.9 wheels, which bundle the CUDA runtime: the host only
# needs an NVIDIA driver >= 575 and the NVIDIA Container Toolkit.

ARG PYTHON_VERSION=3.11

# ── builder ─────────────────────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS builder

ARG TORCH=cpu
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app
# Dependencies first: this layer is reused until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra "${TORCH}"

# ── runtime ─────────────────────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Per-machine settings (app.core.config.Infra); override in docker-compose.yml.
    DATA_DIR=/data \
    MODEL_DEVICE=auto \
    WEB_APP_DIR=/app/web-app \
    # Model downloads go to a volume, so a new container does not download them again.
    HF_HOME=/models/huggingface \
    LOG_LEVEL=info

RUN groupadd --system valemart \
 && useradd --system --gid valemart --home-dir /app --no-create-home valemart \
 && mkdir -p /models /data \
 && chown valemart:valemart /models

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=valemart:valemart app ./app
COPY --chown=valemart:valemart web-app ./web-app

USER valemart
EXPOSE 8000

# Liveness only: readiness (/health/ready) depends on Pinecone and is for load balancers.
# The server listens only after the models are loaded. start-period covers the first
# start, which also downloads them (~3 GB; measured: SigLIP 2 alone took 9 min on a home
# connection); later starts load from the `models` volume in under a minute on GPU.
HEALTHCHECK --interval=30s --timeout=5s --start-period=1200s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
