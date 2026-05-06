-- Migration 002 v2: JD Structured Parsing (complete column set)
-- Target: jobs.jd_structured
-- Handles both fresh install and existing incomplete table.

-- 1. Ensure the table exists with all columns (idempotent ALTERs)
CREATE TABLE IF NOT EXISTS jobs.jd_structured (
    id UUID PRIMARY KEY,
    job_id UUID NOT NULL,
    job_title TEXT DEFAULT '',
    jd_raw TEXT NOT NULL,
    jd_hash TEXT NOT NULL,
    schema_version TEXT DEFAULT '1',
    parser_version TEXT DEFAULT '1',
    status TEXT NOT NULL DEFAULT 'ok',
    error_detail TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Add columns that may not exist yet
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS job_title TEXT DEFAULT '';
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS jd_raw TEXT;
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS jd_hash TEXT;
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS required_skills TEXT[] DEFAULT '{}';
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS preferred_skills TEXT[] DEFAULT '{}';
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS min_years_experience INTEGER;
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS education_level TEXT;
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS schema_version TEXT DEFAULT '1';
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS parser_version TEXT DEFAULT '1';
ALTER TABLE jobs.jd_structured ADD COLUMN IF NOT EXISTS error_detail TEXT DEFAULT '';

-- 2. Add unique constraint (drop old one first if it exists)
ALTER TABLE jobs.jd_structured DROP CONSTRAINT IF EXISTS jd_structured_job_id_jd_hash_key;
ALTER TABLE jobs.jd_structured DROP CONSTRAINT IF EXISTS jd_structured_job_id_jd_hash_schema_version_parser_version_key;
ALTER TABLE jobs.jd_structured
    ADD CONSTRAINT jd_structured_job_id_jd_hash_schema_version_parser_version_key
    UNIQUE (job_id, jd_hash, schema_version, parser_version);

-- 3. Indexes
CREATE INDEX IF NOT EXISTS idx_jd_structured_job_id ON jobs.jd_structured(job_id);
CREATE INDEX IF NOT EXISTS idx_jd_structured_status ON jobs.jd_structured(status);

-- 4. RLS
ALTER TABLE jobs.jd_structured ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'jobs' AND tablename = 'jd_structured' AND policyname = 'anon_insert_jd_structured'
    ) THEN
        CREATE POLICY anon_insert_jd_structured ON jobs.jd_structured FOR INSERT TO anon WITH CHECK (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'jobs' AND tablename = 'jd_structured' AND policyname = 'anon_select_jd_structured'
    ) THEN
        CREATE POLICY anon_select_jd_structured ON jobs.jd_structured FOR SELECT TO anon USING (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'jobs' AND tablename = 'jd_structured' AND policyname = 'anon_update_jd_structured'
    ) THEN
        CREATE POLICY anon_update_jd_structured ON jobs.jd_structured FOR UPDATE TO anon USING (true) WITH CHECK (true);
    END IF;
END $$;
