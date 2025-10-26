# AgVision FastAPI Server
FROM python:3.11-slim

# System deps (optional but helpful for builds using wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /app

# Python deps
COPY requirements.txt .
RUN python -m pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir \
      --trusted-host pypi.org --trusted-host files.pythonhosted.org \
      -r requirements.txt

# App code
COPY agvision/ ./agvision/
COPY start_server.py /app/start_server.py

# PYTHONPATH
ENV PYTHONPATH=/app

# Port
EXPOSE 8000

# Healthcheck (simple Python check)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=2 \
  CMD python -c "import urllib.request,sys; \
r=urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=5); \
sys.exit(0 if r.status==200 else 1)"

# Run server
CMD ["python","-m","uvicorn","agvision.server.app:app","--host","0.0.0.0","--port","8000"]
