# 1. Base image + multi-stage tool binaries
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=ghcr.io/gitleaks/gitleaks:latest /usr/bin/gitleaks /usr/local/bin/gitleaks

# 2. Build args (keeps the Dockerfile repo-agnostic)
ARG TARGET_REPO_URL=https://github.com/DanielBallardP/project-assistant.git
ARG TARGET_BRANCH=main

# 3. Environment variables
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src:/workspace \
    RUFF_CACHE_DIR=/tmp/ruff-cache \
    UV_CACHE_DIR=/tmp/uv-cache \
    PATH="/opt/venv/bin:$PATH"

# 4. Create non-root user (UID 1000), pre-bake target dependencies + bandit into /opt/venv,
#    and set ownership in ONE RUN layer so OverlayFS does not copy-up /opt/venv into a duplicate layer.
RUN useradd -m -u 1000 user \
    && mkdir -p /workspace \
    && apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && git clone --depth 1 --branch "$TARGET_BRANCH" "$TARGET_REPO_URL" /tmp/target \
    && (cd /tmp/target && uv sync --frozen --no-install-project) \
    && uv pip install --python /opt/venv/bin/python bandit \
    && chown -R user:user /opt/venv /workspace \
    && rm -rf /tmp/target /tmp/uv-cache \
    && apt-get purge -y --auto-remove git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 5. Lock runtime into offline / no-sync mode
ENV UV_OFFLINE=1 \
    UV_NO_SYNC=1

WORKDIR /workspace
USER user
