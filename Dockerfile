# ============================================================
# Stage 1: Builder – install dependencies with uv
# ============================================================
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

WORKDIR /app

# Copy dependency manifest first (better layer caching)
# README.md must be present because pyproject.toml declares it as the readme
COPY pyproject.toml README.md ./
COPY .env.example ./.env

# Install all dependencies into /app/.venv
RUN uv sync --no-dev --frozen 2>/dev/null || uv sync --no-dev

# ============================================================
# Stage 2: Runtime image
# ============================================================
FROM python:3.11-slim-bookworm AS runtime

# Install OS-level dependencies for PDF processing and numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed virtualenv from builder
COPY --from=builder /app/.venv /app/.venv

# Copy source code
COPY src/ ./src/
COPY app.py ./
COPY .streamlit/ ./.streamlit/

# Copy env file (overrideable via Docker secrets or env vars)
COPY .env.example ./.env

# Activate venv by prepending to PATH
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
# Disable Streamlit's file watcher to prevent torchvision introspection warnings
ENV STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

# Create directories that the application needs at runtime
RUN mkdir -p /app/data/uploads /app/data

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# Entry point
ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.port=8501", \
    "--server.address=0.0.0.0", \
    "--server.headless=true", \
    "--browser.gatherUsageStats=false"]
