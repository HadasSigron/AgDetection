# AgVision FastAPI Server
FROM python:3.11-slim

# System deps (CA certs for SSL, build tools for pycocotools, libgomp for scikit-learn)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential libgomp1 \
 && update-ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Make pip use a global config (fix SSL + add PyTorch CPU index)
RUN mkdir -p /etc/pip && printf "%s\n" \
    "[global]" \
    "index-url = https://pypi.org/simple" \
    "extra-index-url = https://download.pytorch.org/whl/cpu" \
    "trusted-host = pypi.org files.pythonhosted.org download.pytorch.org" \
    "timeout = 60" \
    > /etc/pip.conf

WORKDIR /app

# Copy requirements first (for better layer caching)
COPY requirements.txt .

# Upgrade pip tooling, then install all deps (torch picked up via extra-index-url)
# Use a pip cache mount to speed up rebuilds
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Sanity checks: fail fast if core deps are missing
RUN python - <<'PY'
import torch, torchvision, torchaudio
import sklearn
import pycocotools
import cv2
print("Sanity OK")
PY

# App code
COPY agvision/ ./agvision/
COPY start_server.py /app/start_server.py

# Runtime env
ENV PYTHONPATH=/app

# Health & port
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=2 \
  CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=5); sys.exit(0 if r.status==200 else 1)"

# Run server
CMD ["python","-m","uvicorn","agvision.server.app:app","--host","0.0.0.0","--port","8000"]
