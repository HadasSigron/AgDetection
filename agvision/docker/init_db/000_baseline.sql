BEGIN;

-- Ensure UUID extension is available
CREATE EXTENSION IF NOT EXISTS "uuid-ossp" WITH SCHEMA public;

-- ==== ENUM types ====
CREATE TYPE public.domain_type AS ENUM ('weed', 'plant_disease', 'fruit', 'uav');
CREATE TYPE public.job_status  AS ENUM ('pending', 'running', 'completed', 'failed', 'cancelled');
CREATE TYPE public.model_format AS ENUM ('onnx', 'pytorch', 'tensorrt');
CREATE TYPE public.task_type AS ENUM ('detection', 'segmentation', 'classification');

-- ==== Trigger helper ====
CREATE FUNCTION public.update_updated_at_column() RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$;

-- ==== Tables ====

-- users
CREATE TABLE public.users (
    id          uuid PRIMARY KEY DEFAULT public.uuid_generate_v4(),
    username    varchar(255) NOT NULL UNIQUE,
    email       varchar(255) NOT NULL UNIQUE,
    created_at  timestamptz DEFAULT CURRENT_TIMESTAMP,
    updated_at  timestamptz DEFAULT CURRENT_TIMESTAMP
);

-- models
CREATE TABLE public.models (
    id          uuid PRIMARY KEY DEFAULT public.uuid_generate_v4(),
    name        varchar(255) NOT NULL,
    task        public.task_type NOT NULL,
    domain      public.domain_type NOT NULL,
    format      public.model_format NOT NULL,
    arch         varchar(255), 
    path        text NOT NULL,
    metadata    jsonb DEFAULT '{}'::jsonb,
    created_at  timestamptz DEFAULT CURRENT_TIMESTAMP,
    updated_at  timestamptz DEFAULT CURRENT_TIMESTAMP,
    created_by  uuid
);

-- benchmarks
CREATE TABLE public.benchmarks (
    id           uuid PRIMARY KEY DEFAULT public.uuid_generate_v4(),
    name         varchar(255) NOT NULL,
    task         public.task_type NOT NULL,
    domain       public.domain_type NOT NULL,
    path         text NOT NULL,
    metadata     jsonb DEFAULT '{}'::jsonb,
    created_at   timestamptz DEFAULT CURRENT_TIMESTAMP,
    updated_at   timestamptz DEFAULT CURRENT_TIMESTAMP,
    created_by   uuid,
    dataset_kind varchar(50) NOT NULL DEFAULT 'unknown'
);

-- jobs
CREATE TABLE public.jobs (
    id           uuid PRIMARY KEY DEFAULT public.uuid_generate_v4(),
    -- run_id column removed
    model_id     uuid,
    benchmark_id uuid,
    status       public.job_status NOT NULL DEFAULT 'pending',
    progress     jsonb DEFAULT '{}'::jsonb,
    metrics      jsonb DEFAULT '{}'::jsonb,
    config       jsonb NOT NULL,
    started_at   timestamptz,
    completed_at timestamptz,
    created_at   timestamptz DEFAULT CURRENT_TIMESTAMP,
    updated_at   timestamptz DEFAULT CURRENT_TIMESTAMP,
    created_by   uuid
);

-- artifacts
CREATE TABLE public.artifacts (
    id         uuid PRIMARY KEY DEFAULT public.uuid_generate_v4(),
    job_id     uuid,
    name       varchar(255) NOT NULL,
    type       varchar(50) NOT NULL,
    path       text NOT NULL,
    metadata   jsonb DEFAULT '{}'::jsonb,
    created_at timestamptz DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT artifacts_job_id_name_key UNIQUE (job_id, name)
);

-- ==== Indexes ====

-- models
CREATE INDEX idx_models_task        ON public.models USING btree (task);
CREATE INDEX idx_models_domain      ON public.models USING btree (domain);
CREATE INDEX idx_models_format      ON public.models USING btree (format);
CREATE INDEX idx_models_task_domain ON public.models USING btree (task, domain);

-- expression/partial unique indexes on models
CREATE UNIQUE INDEX IF NOT EXISTS models_path_unique
  ON public.models ((lower(path)));

CREATE UNIQUE INDEX IF NOT EXISTS models_weights_sha256_unique
  ON public.models ((metadata->>'weights_sha256'))
  WHERE (metadata ? 'weights_sha256');

-- benchmarks
CREATE INDEX idx_benchmarks_task         ON public.benchmarks USING btree (task);
CREATE INDEX idx_benchmarks_domain       ON public.benchmarks USING btree (domain);
CREATE INDEX idx_benchmarks_task_domain  ON public.benchmarks USING btree (task, domain);
CREATE INDEX idx_benchmarks_dataset_kind ON public.benchmarks USING btree (dataset_kind);

-- jobs
CREATE INDEX idx_jobs_model_id     ON public.jobs USING btree (model_id);
CREATE INDEX idx_jobs_benchmark_id ON public.jobs USING btree (benchmark_id);
CREATE INDEX idx_jobs_status       ON public.jobs USING btree (status);
CREATE INDEX idx_jobs_created_at   ON public.jobs USING btree (created_at);

-- artifacts
CREATE INDEX idx_artifacts_job_id ON public.artifacts USING btree (job_id);

-- benchmarks unique
ALTER TABLE ONLY public.benchmarks
  ADD CONSTRAINT benchmarks_name_domain_key UNIQUE (name, domain);

-- ==== Triggers ====
CREATE TRIGGER update_users_updated_at
BEFORE UPDATE ON public.users
FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();

CREATE TRIGGER update_models_updated_at
BEFORE UPDATE ON public.models
FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();

CREATE TRIGGER update_benchmarks_updated_at
BEFORE UPDATE ON public.benchmarks
FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();

CREATE TRIGGER update_jobs_updated_at
BEFORE UPDATE ON public.jobs
FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();

-- ==== Foreign keys ====
ALTER TABLE ONLY public.models
  ADD CONSTRAINT models_created_by_fkey
  FOREIGN KEY (created_by) REFERENCES public.users(id);

ALTER TABLE ONLY public.benchmarks
  ADD CONSTRAINT benchmarks_created_by_fkey
  FOREIGN KEY (created_by) REFERENCES public.users(id);

ALTER TABLE ONLY public.jobs
  ADD CONSTRAINT jobs_model_id_fkey
  FOREIGN KEY (model_id) REFERENCES public.models(id);

ALTER TABLE ONLY public.jobs
  ADD CONSTRAINT jobs_benchmark_id_fkey
  FOREIGN KEY (benchmark_id) REFERENCES public.benchmarks(id);

ALTER TABLE ONLY public.jobs
  ADD CONSTRAINT jobs_created_by_fkey
  FOREIGN KEY (created_by) REFERENCES public.users(id);

ALTER TABLE ONLY public.artifacts
  ADD CONSTRAINT artifacts_job_id_fkey
  FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;

COMMIT;
