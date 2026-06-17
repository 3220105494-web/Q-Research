# syntax=docker/dockerfile:1
FROM python:3.14-slim

# Create non-root user
RUN useradd --create-home --shell /bin/bash qresearch

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copy source code (excluding .env, git history, __pycache__)
COPY src/ ./src/
COPY configs/ ./configs/
COPY demo/ ./demo/
COPY README.md ./

# Switch to non-root user
USER qresearch

# Expose ports
EXPOSE 8000 8501

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

# Default: run API server in demo mode
ENV QRESEARCH_PROVIDER=fake
CMD ["uv", "run", "qresearch", "api"]
