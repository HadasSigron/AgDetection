BEGIN;

-- Add architecture column to jobs table (idempotent)
ALTER TABLE IF EXISTS public.jobs
ADD COLUMN IF NOT EXISTS arch varchar(255);

COMMIT;