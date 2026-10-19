# syntax=docker/dockerfile:1
# Multi-stage image used for BOTH the API and the worker (different commands in docker-compose.yml).
# GPU workers: build with  --build-arg BASE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime  and run with the NVIDIA runtime.
ARG BASE=python:3.12-slim

FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ${BASE}
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_AUTOINSTALL=false
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY backend ./backend
COPY evaluator ./evaluator
COPY worker ./worker
COPY configs ./configs
COPY scripts ./scripts
COPY --from=ui /ui/dist ./frontend/dist
# run unprivileged; the evaluation child additionally runs with a scrubbed environment
RUN useradd -m -u 10001 automlops && mkdir -p /data /storage /models && chown -R automlops /data /storage /models /app
USER automlops
ENV AUTOMLOPS_DATA_DIR=/data AUTOMLOPS_STORAGE_ROOT=/storage AUTOMLOPS_MODELS_ROOT=/models \
    AUTOMLOPS_CACHE_ROOT=/data/cache AUTOMLOPS_JOBS_ROOT=/data/jobs
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
