BEGIN;

-- Add arch column to models if missing
ALTER TABLE IF EXISTS public.models
    ADD COLUMN IF NOT EXISTS arch varchar(255);


COMMIT;