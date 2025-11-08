# AgVision Base Image (Server/Workers/Flower)
FROM python:3.11-slim

# System deps (CA certs, build tools, OpenMP for sklearn)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential libgomp1 \
 && update-ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Pip via ENV (no pip.conf conflicts)
ENV PIP_INDEX_URL="https://pypi.org/simple" \
    PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cpu" \
    PIP_TRUSTED_HOST="pypi.org files.pythonhosted.org download.pytorch.org" \
    PIP_DEFAULT_TIMEOUT="60"

WORKDIR /app

# Dependencies first for better layer caching
COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Fail fast if core deps are missing
RUN python - <<'PY'
import torch, torchvision, torchaudio
import sklearn, pycocotools
import cv2
print("Sanity OK")
PY

# App code
COPY agvision/ ./agvision/
COPY start_server.py /app/start_server.py

# Runtime
ENV PYTHONPATH=/app

# Role-aware healthcheck (default role=server)
ENV APP_ROLE=server
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import os,sys,urllib.request; \
r=os.getenv('APP_ROLE','server'); \
sys.exit(0 if r!='server' else (0 if urllib.request.urlopen('http://localhost:8000/api/v1/health',timeout=5).status==200 else 1))"

# Default command (servers run FastAPI)
CMD ["python","-m","uvicorn","agvision.server.app:app","--host","0.0.0.0","--port","8000"]
