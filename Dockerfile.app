FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
# ---- prevent the 351MB nvidia-nccl-cu12 CUDA wheel ----
# xgboost declares it as a runtime dep on Linux x86_64, but we run CPU-only.
# Install a stub so pip considers the requirement satisfied and skips the
# real download. Saves ~350 MB per image.
RUN mkdir -p /tmp/nccl-stub/nvidia_nccl_cu12 && \
    printf 'from setuptools import setup\nsetup(name="nvidia-nccl-cu12", version="2.32.3")\n' \
        > /tmp/nccl-stub/setup.py && \
    touch /tmp/nccl-stub/nvidia_nccl_cu12/__init__.py && \
    pip install --no-cache-dir /tmp/nccl-stub && \
    rm -rf /tmp/nccl-stub

RUN pip install --no-cache-dir -e ".[boosting,api]" || \
    pip install --no-cache-dir -e "."

COPY src ./src
COPY pipelines ./pipelines
COPY configs ./configs

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]