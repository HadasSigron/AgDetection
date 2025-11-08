#!/usr/bin/env bash
set -euo pipefail

: "${PGHOST:=db}"
: "${PGPORT:=5432}"
: "${PGUSER:=aguser}"
: "${PGPASSWORD:=agpassword}"
: "${PGDATABASE:=agdetection}"
: "${MIGRATIONS_DIR:=/migrations}"

export PGPASSWORD

# 1) Ensure tracking table exists
psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 -c '
CREATE TABLE IF NOT EXISTS public.schema_migrations (
  version   text PRIMARY KEY,
  applied_at timestamptz DEFAULT now()
);'

# 2) Apply only new migration files (sorted)
for f in $(ls -1 "$MIGRATIONS_DIR"/*.sql 2>/dev/null | sort); do
  base=$(basename "$f")
  exists=$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -tA -c \
           "SELECT 1 FROM public.schema_migrations WHERE version = '$base' LIMIT 1;")
  if [[ -z "$exists" ]]; then
    echo "Applying $base ..."
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 -f "$f"
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 -c \
         "INSERT INTO public.schema_migrations(version) VALUES ('$base');"
    echo "âœ“ $base applied"
  else
    echo "Skipping $base (already applied)"
  fi
done

echo "All migrations up to date."
