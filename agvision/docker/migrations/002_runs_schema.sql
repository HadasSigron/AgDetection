BEGIN;

CREATE TABLE IF NOT EXISTS runs (
    id SERIAL PRIMARY KEY,
    task TEXT NOT NULL,
    domain TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at DOUBLE PRECISION,
    updated_at DOUBLE PRECISION,
    total_samples INTEGER NOT NULL,
    processed_samples INTEGER NOT NULL DEFAULT 0,
    run_dir TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_status
    ON runs(status);

CREATE INDEX IF NOT EXISTS idx_runs_config_model
    ON runs(config_hash, model_hash);

CREATE TABLE IF NOT EXISTS run_batches (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    batch_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at DOUBLE PRECISION,
    finished_at DOUBLE PRECISION,
    UNIQUE (run_id, batch_index)
);

CREATE INDEX IF NOT EXISTS idx_run_batches_run_id
    ON run_batches(run_id);

CREATE TABLE IF NOT EXISTS run_samples (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    dataset_sample_id TEXT NOT NULL,
    sample_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    batch_index INTEGER NOT NULL,
    metrics_json TEXT,
    UNIQUE (run_id, dataset_sample_id)
);

CREATE INDEX IF NOT EXISTS idx_run_samples_run_id
    ON run_samples(run_id);

CREATE INDEX IF NOT EXISTS idx_run_samples_run_batch_status
    ON run_samples(run_id, batch_index, status);

COMMIT;
