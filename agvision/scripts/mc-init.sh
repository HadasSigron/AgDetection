#!/bin/sh
set -eu

echo "[mc] Using creds: ${S3_ACCESS_KEY}/${S3_SECRET_KEY}"

i=0
until mc alias set local http://minio:9000 "${S3_ACCESS_KEY}" "${S3_SECRET_KEY}"; do
  i=$((i+1))
  echo "[mc] Not ready yet... retry ${i}/30"
  [ "${i}" -ge 30 ] && echo "[mc] ERROR: cannot connect to MinIO" && exit 1
  sleep 2
done

echo "[mc] Alias set OK"
mc mb -p local/models    || true
mc mb -p local/datasets  || true
mc mb -p local/artifacts || true
mc mb -p local/metrics   || true
mc mb -p "local/${CACHE_BUCKET:-cache}" || true

mc ls local
echo "[mc] Buckets ready."
