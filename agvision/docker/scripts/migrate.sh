#!/usr/bin/env bash
set -euo pipefail

: "${PGHOST:=db}"
: "${PGPORT:=5432}"        # internal container port
: "${PGUSER:=aguser}"
: "${PGPASSWORD:=agpassword}"
: "${PGDATABASE:=agdetection}"
: "${MIGRATIONS_DIR:=/migrations}"

export PGPASSWORD

# 1) Ensure tracking table exists (use heredoc to avoid quoting issues)
psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 <<'SQL'
CREATE TABLE IF NOT EXISTS public.schema_migrations (
  version    text PRIMARY KEY,
  applied_at timestamptz DEFAULT now()
);
SQL

# 2) Apply only new migration files (sorted)
shopt -s nullglob
for f in "$MIGRATIONS_DIR"/*.sql; do
  base="$(basename "$f")"
  exists="$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -qtAX \
    -c "SELECT 1 FROM public.schema_migrations WHERE version = '$base' LIMIT 1;")"

  if [[ -z "$exists" ]]; then
    echo "Applying $base ..."
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 -f "$f"
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" -v ON_ERROR_STOP=1 \
      -c "INSERT INTO public.schema_migrations(version) VALUES ('$base');"
    echo "[OK] $base applied"
  else
    echo "Skipping $base (already applied)"
  fi
done

echo "All migrations up to date."