# core/io/s3_cache.py
from __future__ import annotations
import json, io, os
from typing import Optional
from botocore.exceptions import ClientError
from .minio_service import _client as _s3_client, ensure_bucket_exists, object_exists

class S3Cache:
    """
    Cache for per-sample pred.json files using boto.
    ENV:
      CACHE_BUCKET=cache
      CACHE_PREFIX=samples
    """
    def __init__(self, *, bucket: str | None = None, prefix: str | None = None):
        self.bucket = bucket or os.getenv("CACHE_BUCKET", "cache")
        self.prefix = (prefix or os.getenv("CACHE_PREFIX", "samples")).strip("/")
        ensure_bucket_exists(self.bucket)
        self._s3 = _s3_client()

    @classmethod
    def from_env(cls) -> "S3Cache":
        return cls(bucket=os.getenv("CACHE_BUCKET", "cache"),
                   prefix=os.getenv("CACHE_PREFIX", "samples"))

    def _key(self, sample_key: str, name: str = "pred.json") -> str:
        return f"{self.prefix}/{sample_key}/{name}"

    def exists_pred(self, sample_key: str) -> bool:
        """Check if pred.json exists for the given sample key."""
        return object_exists(self.bucket, self._key(sample_key, "pred.json"))

    def load_pred(self, sample_key: str) -> Optional[dict]:
        """Load pred.json for the given sample key from S3 (if exists)."""
        key = self._key(sample_key, "pred.json")
        try:
            obj = self._s3.get_object(Bucket=self.bucket, Key=key)
            return json.loads(obj["Body"].read().decode("utf-8"))
        except ClientError:
            return None
        except Exception:
            return None

    def save_pred(self, sample_key: str, pred: dict) -> None:
        """Save pred.json for the given sample key to S3."""
        body = json.dumps(pred, ensure_ascii=False).encode("utf-8")
        self._s3.put_object(
            Bucket=self.bucket,
            Key=self._key(sample_key, "pred.json"),
            Body=io.BytesIO(body),
            ContentType="application/json",
        )
