-- Migration 003: Unify ATS tables under jobs schema
-- 1. Ensure jobs.jd_structured exists
-- 2. Copy rows from public.ats_jd_structured to jobs.jd_structured
-- 3. Do NOT drop public.ats_jd_structured yet (backup safety)

-- Step 1: Create jobs.jd_structured if it does not exist
CREATE TABLE IF NOT EXISTS jobs.jd_structured (
    id UUID PRIMARY KEY,
    job_id UUID NOT NULL,
    job_title TEXT DEFAULT '',
    required_skills TEXT[] DEFAULT '{}',
    preferred_skills TEXT[] DEFAULT '{}',
    min_years_experience INTEGER,
    education_level TEXT,
    jd_raw TEXT NOT NULL,
    jd_hash TEXT NOT NULL,
    schema_version TEXT DEFAULT '1',
    parser_version TEXT DEFAULT '1',
    status TEXT NOT NULL DEFAULT 'ok',
    error_detail TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE jobs.jd_structured
    ADD CONSTRAINT jd_structured_job_id_jd_hash_schema_version_parser_version_key
    UNIQUE (job_id, jd_hash, schema_version, parser_version);

CREATE INDEX IF NOT EXISTS idx_jd_structured_job_id ON jobs.jd_structured(job_id);
CREATE INDEX IF NOT EXISTS idx_jd_structured_status ON jobs.jd_structured(status);

ALTER TABLE jobs.jd_structured ENABLE ROW LEVEL SECURITY;

-- RLS policies for anon role (parser writes, batch_score reads)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE tablename = 'jd_structured' AND schemaname = 'jobs'
        AND policyname = 'anon_insert_jd_structured'
    ) THEN
        CREATE POLICY anon_insert_jd_structured ON jobs.jd_structured FOR INSERT TO anon WITH CHECK (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE tablename = 'jd_structured' AND schemaname = 'jobs'
        AND policyname = 'anon_select_jd_structured'
    ) THEN
        CREATE POLICY anon_select_jd_structured ON jobs.jd_structured FOR SELECT TO anon USING (true);
    END IF;
END $$;

-- Step 2: Copy existing rows from public.ats_jd_structured
INSERT INTO jobs.jd_structured (
    id, job_id, job_title, required_skills, preferred_skills,
    min_years_experience, education_level, jd_raw, jd_hash,
    schema_version, parser_version, status, error_detail, created_at
)
SELECT
    id, job_id, job_title, required_skills, preferred_skills,
    min_years_experience, education_level, jd_raw, jd_hash,
    schema_version, parser_version, status, error_detail, created_at
FROM public.ats_jd_structured
ON CONFLICT (job_id, jd_hash, schema_version, parser_version) DO NOTHING;

-- Step 3: Refresh PostgREST schema cache
NOTIFY pgrst, 'reload schema';
