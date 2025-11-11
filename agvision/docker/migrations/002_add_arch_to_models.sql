BEGIN;

-- Add arch column to models if missing
ALTER TABLE IF EXISTS public.models
    ADD COLUMN IF NOT EXISTS arch varchar(255);

-- Remove arch from jobs if it exists
ALTER TABLE IF EXISTS public.jobs
    DROP COLUMN IF EXISTS arch;

COMMIT;
