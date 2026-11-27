# Multi-stage Dockerfile for FraudSpotter (FastAPI backend + React frontend)

# ─── Stage 1: Build React frontend ───────────────────────────────────────────
FROM node:20-alpine AS frontend-build

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ─── Stage 2: Python backend + serve built frontend ──────────────────────────
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Install minimal system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image size small, then project deps
COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi "uvicorn[standard]" python-multipart huggingface_hub

# Copy application code
COPY src/ ./src/
COPY app/ ./app/
COPY bots/ ./bots/
COPY config.yaml ./

# Optional local model checkpoints:
# .dockerignore excludes heavy model weights (models/* except .gitkeep) so the
# container stays lean for free-tier cloud deploys. Set HF_MODEL_NAMESPACE (or
# FRAUDSPOTTER_HF_REPO_<MODEL>_<DATASET>) at runtime to fetch models from
# Hugging Face Hub via src/utils.py resolve_model_dir().
# To bake local weights into the image instead, remove `models/*` from .dockerignore.
COPY models/ ./models/

# Ensure runtime directories exist for claim store / static figures
RUN mkdir -p data outputs/figures

# Copy built React SPA from Stage 1
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

EXPOSE 7860
CMD ["python", "app/api_server.py"]
