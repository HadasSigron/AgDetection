"""
Thin MinIO/S3 client using boto3.

Utilities:
- ensure_bucket_exists, object_exists
- download_object, upload_object
- iter_objects, mirror_prefix (with skip_existing best-effort)
- upload_dir_recursive

All functions are idempotent and safe to call multiple times.
"""

from __future__ import annotations
from pathlib import Path
from typing import Iterator, Optional

import os
import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from .minio_config import get_s3_config


def _normalize_endpoint_url(raw_endpoint: str, secure: bool) -> str:
    """
    Return a valid endpoint_url for boto3:
    - If schema is missing, add http/https depending on `secure`.
    - If schema exists, keep it as is.
    """
    ep = (raw_endpoint or "").strip()
    if not ep:
        raise RuntimeError("S3 endpoint is empty (check your configuration/env).")
    if "://" not in ep:
        ep = ("https://" if secure else "http://") + ep
    return ep


def _client():
    cfg = get_s3_config()
    endpoint_url = _normalize_endpoint_url(cfg.endpoint, bool(cfg.secure))

    # Note: do not pass use_ssl; when endpoint_url already has a schema, it is redundant and can be confusing.
    # verify=False when working over HTTP (local), True for HTTPS.
    return boto3.session.Session().client(
        "s3",
        aws_access_key_id=cfg.access_key,          # S3_ACCESS_KEY
        aws_secret_access_key=cfg.secret_key,      # S3_SECRET_KEY
        endpoint_url=endpoint_url,                 # e.g. http://localhost:9000 or http://minio:9000
        region_name=(cfg.region or "us-east-1"),   # us-east-1 by default
        config=BotoConfig(
            signature_version="s3v4",
            s3={"addressing_style": "path"}
        ),
        verify=True if cfg.secure else False,
    )


def ensure_bucket_exists(bucket: str) -> None:
    """
    Create the bucket if it doesn't exist.
    MinIO accepts CreateBucket without LocationConstraint.
    """
    s3 = _client()
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)


def object_exists(bucket: str, key: str) -> bool:
    """Return True if object exists in bucket/key."""
    s3 = _client()
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def download_object(bucket: str, key: str, dst_path: Path) -> None:
    """
    Download a single object to dst_path (overwrites).
    Creates parent dirs as needed.
    """
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    _client().download_file(bucket, key, str(dst_path))


def upload_object(bucket: str, key: str, src_path: Path, make_public: bool = False) -> None:
    """
    Upload a local file to s3://bucket/key.
    Creates the bucket if needed.
    """
    ensure_bucket_exists(bucket)
    _client().upload_file(str(src_path), bucket, key)
    if make_public:
        _client().put_object_acl(Bucket=bucket, Key=key, ACL="public-read")


def iter_objects(bucket: str, prefix: str) -> Iterator[dict]:
    """
    Yield S3 objects under a given prefix (recursively).
    Skips zero-sized 'directory placeholders' ending with '/'.
    """
    s3 = _client()
    token: Optional[str] = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kwargs)
        for item in resp.get("Contents", []):
            key = item.get("Key", "")
            if not key or key.endswith("/"):
                continue
            yield item
        if resp.get("IsTruncated"):
            token = resp.get("NextContinuationToken")
        else:
            break


def mirror_prefix(bucket: str, prefix: str, dst_root: Path, skip_existing: bool = True) -> None:
    """
    Mirror all objects under s3://bucket/prefix into dst_root, preserving structure.
    If skip_existing=True, local files with same size are not re-downloaded (best-effort).
    """
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    for obj in iter_objects(bucket, prefix):
        key = obj["Key"]
        size = int(obj.get("Size", 0))
        rel = key[len(prefix):].lstrip("/")
        dst = dst_root / rel

        if skip_existing and dst.exists():
            try:
                if dst.stat().st_size == size:
                    continue
            except FileNotFoundError:
                pass

        download_object(bucket, key, dst)


def upload_dir_recursive(bucket: str, prefix: str, local_dir: Path) -> None:
    """
    Recursively upload local_dir contents into s3://bucket/prefix.
    Path mapping: local_dir/rel -> prefix/rel
    """
    ensure_bucket_exists(bucket)
    local_dir = Path(local_dir)
    for p in local_dir.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(local_dir).as_posix()
        key = f"{prefix.rstrip('/')}/{rel}"
        upload_object(bucket, key, p)
