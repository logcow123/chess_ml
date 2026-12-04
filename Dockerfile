# Chess Move Predictor app: one image, one container.  `docker compose up` → http://localhost:8000
# Works on Apple Silicon (arm64) and Intel/AMD (amd64).

# ---- 1. Build the React frontend -------------------------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /build
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build

# ---- 2. Python runtime: FastAPI + CPU PyTorch + Maia-2 + Stockfish -----------------------------
FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    STOCKFISH_PATH=/usr/games/stockfish \
    MODELS_DIR=/app/models

RUN apt-get update \
 && apt-get install -y --no-install-recommends stockfish \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt .
RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-app.txt \
 && pip install --no-deps maia2==0.10.0

# Backend, tests and (if present) your src/chesspred package; .dockerignore keeps everything else out.
COPY . .
COPY --from=frontend /build/dist app/frontend/dist

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
