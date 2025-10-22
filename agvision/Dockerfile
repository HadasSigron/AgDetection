# Dockerfile
# Purpose: Run the app from source WITHOUT installing the local package (no `pip install .`).
# Notes:
#   - We DO NOT install the project itself. The code is executed directly from /workspace via PYTHONPATH.
#   - Third-party deps installation is OPTIONAL:
#       * Offline (wheelhouse) path is supported if you provide `vendor/` + `requirements.txt`.
#       * Online installation is intentionally commented out to avoid SSL/proxy issues.
#   - Keep docker-compose volume mount: `- ./:/workspace` so you always run the latest source.

FROM python:3.11-slim

# 1) System dependencies (adjust per your project needs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential git ffmpeg libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 2) (Optional) If your org uses TLS inspection, add the corporate Root CA:
# COPY certs/*.crt /usr/local/share/ca-certificates/
# RUN update-ca-certificates || true

# 3) Global pip settings to better tolerate proxy/SSL constraints (dev only)
ENV PIP_DEFAULT_TIMEOUT=60 \
    PIP_INDEX_URL=https://pypi.org/simple \
    PIP_TRUSTED_HOST=pypi.org \
    PIP_EXTRA_TRUSTED_HOST=files.pythonhosted.org

# 4) Workspace root; we will run the app directly from here
WORKDIR /workspace

# 5) Copy only minimal files that do not invalidate cache often
#    (We do NOT install the project! No `pip install .` here.)
COPY pyproject.toml README.md ./

# 6) OPTIONAL: Pre-install build tools to support native wheels if you later install deps
RUN pip install --no-cache-dir setuptools wheel

# 7) Copy the source tree (so the container can run even without the bind mount,
#    but compose should still mount the live tree: - ./:/workspace)
COPY core ./core
COPY ui ./ui
COPY tests ./tests
COPY configs ./configs
COPY data ./data
COPY runs ./runs

# 8) OPTIONAL DEPENDENCIES (choose ONE of the following):

## (A) OFFLINE (recommended when Internet/SSL is problematic):
##     Provide `requirements.txt` + pre-downloaded wheels under ./vendor on build context.
##     This block installs deps ONLY if both exist; otherwise it skips gracefully.
RUN if [ -f requirements.txt ] && [ -d vendor ]; then \
      echo "[INFO] Installing third-party deps from ./vendor (offline)..." && \
      pip install --no-cache-dir --no-index --find-links=vendor -r requirements.txt || true ; \
    else \
      echo "[INFO] No vendor/ or requirements.txt found; skipping third-party deps install."; \
    fi

## (B) ONLINE (commented out by default to avoid SSL issues):
## RUN if [ -f requirements.txt ]; then \
##       echo "[INFO] Installing third-party deps from PyPI (online)..." && \
##       pip install --no-cache-dir -r requirements.txt ; \
##     else \
##       echo "[INFO] requirements.txt not found; skipping."; \
##     fi

# 9) IMPORTANT: run from source, no package install.
#    We set PYTHONPATH so `python -m ui.app` works without installing the project.
ENV PYTHONPATH=/workspace

# 10) Default command (can be overridden by docker-compose)
#     Use `python -m ui.app` (NOT agvision.ui.app) because we are NOT installing a top-level package.
CMD ["python", "-m", "ui.app"]
