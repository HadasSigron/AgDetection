"""
Tiny smoke test:
- Reads config from environment (via MinioService default).
- Uploads a small file to the 'models' bucket under 'smoke/'.
- Lists the key and downloads it back.

Run:
    python -m scripts.minio_smoke
Expected:
    OK: hello-minio
"""
from pathlib import Path
from agvision.core.io.minio_service import MinioService
from agvision.core.io.minio_config import load_minio_config

def main():
    cfg = load_minio_config()
    svc = MinioService(cfg)

    # Upload
    local = Path("tmp_upload.txt"); local.write_text("hello-minio", encoding="utf-8")
    key = "smoke/hello.txt"
    svc.upload_file(cfg.bucket_models, key, local)

    # List
    keys = svc.list_objects(cfg.bucket_models, "smoke/")
    assert key in keys, f"Key not found: {key}"

    # Download
    out = Path("tmp_download.txt")
    svc.download_file(cfg.bucket_models, key, out)
    print("OK:", out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
