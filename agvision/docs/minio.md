# AgVision — S3/MinIO Integration (Team README)

> This README explains how each teammate sets up a **local MinIO** (S3-compatible) and connects AgVision to it, matching our implemented storage API and Runner flow. It also covers key conventions, environment variables, end‑to‑end behavior, tests, and how to switch to AWS S3 with no code changes.

---

## 1) What we implemented

* **Storage wrapper** (`storage_service.py`):

  * `upload_file(bucket, key, path)`
  * `download_file(bucket, key, dest, skip_if_exists=True)`
  * `list_objects(bucket, prefix)`
  * `delete_object(bucket, key)`
  * Retries/backoff and proper logging on network errors.
* **Runner integration**:

  * **Pre‑run**: auto‑download **model** and **dataset** to local cache when missing.

    * Models: `models/{model_name}/{version}/model.onnx`
    * Datasets: `datasets/{dataset_name}/{version}/dataset.zip`
  * **In‑run**: write partial outputs (overlays, intermediate logs) to `artifacts/{run_id}/...`.
  * **Post‑run**: upload `metrics/{run_id}/metrics.json` (+ `report.csv`, logs).
  * **Resume**: if partials exist under `artifacts/{run_id}/`, we continue from last checkpoint.
  * **UI**: after completion, a **single link** appears — *Download all artifacts of this run* — that downloads everything for the current run to the local `run_dir`.

---

## 2) Prerequisites

* Docker Desktop (Windows/macOS) or Docker Engine (Linux).
* Ports **9000** (S3 API) and **9001** (Web Console) available.
* AgVision repository cloned locally and Python env ready (if running outside Docker).

> We are using **per‑developer local MinIO**. There is no shared server; each teammate runs identical buckets locally.

---

## 3) Spin up local MinIO (per developer)

Create `minio/docker-compose.minio.local.yml`:

```yaml
version: "3.9"
services:
  minio:
    image: minio/minio:latest
    container_name: agvision-minio
    command: server /data --console-address ":9001"
    ports:
      - "9000:9000"   # S3-compatible API
      - "9001:9001"   # Web Console
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: Agdetection_Team
    volumes:
      - ~/.agvision/minio_data:/data
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/ready"]
      interval: 4s
      timeout: 2s
      retries: 20

  mc:
    image: minio/mc:latest
    container_name: agvision-minio-mc
    depends_on:
      minio:
        condition: service_healthy
    entrypoint: ["/bin/sh", "-c"]
    command: >
      mc alias set local http://minio:9000 minioadmin Agdetection_Team &&
      mc mb -p local/models || true &&
      mc mb -p local/datasets || true &&
      mc mb -p local/artifacts || true &&
      mc mb -p local/metrics || true &&
      echo "MinIO buckets ready."
    restart: "no"
```

Start it:

```bash
docker compose -f minio/docker-compose.minio.local.yml up -d
```

Open the console at **[http://localhost:9001](http://localhost:9001)** (user: `minioadmin`, pass: `Agdetection_Team`). You should see 4 buckets: `models`, `datasets`, `artifacts`, `metrics`.

> If ports are busy, change the left side of the port mappings (e.g., `9002:9000`, `9003:9001`) and adjust `S3_ENDPOINT` accordingly.

---

## 4) Environment variables (copy `.env.example` → `.env.local`)

Create `.env.example` at repo root (already provided):

```env
# S3 (MinIO)
S3_ENDPOINT=http://localhost:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=Agdetection_Team
S3_SECURE=false
S3_REGION=us-east-1

# Buckets (default names used by our code)
MODELS_BUCKET=models
DATASETS_BUCKET=datasets
ARTIFACTS_BUCKET=artifacts
METRICS_BUCKET=metrics
```

Each teammate should create `.env.local` from the example and load it before running the app (or configure the IDE to load these env vars).

**macOS/Linux** (bash/zsh):

```bash
export $(grep -v '^#' .env.local | xargs)
```

**Windows PowerShell**:

```powershell
Get-Content .env.local | ForEach-Object {
  if ($_ -match '^
```
