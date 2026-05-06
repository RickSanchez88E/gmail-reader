-- Migration 002 v3: JD Structured Parsing table, in public schema
-- Using public.ats_jd_structured (same schema as ats_resumes / ats_scores)
-- so anon role works without extra grants.

CREATE TABLE IF NOT EXISTS public.ats_jd_structured (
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

ALTER TABLE public.ats_jd_structured
    ADD CONSTRAINT ats_jd_structured_job_id_jd_hash_schema_version_parser_version_key
    UNIQUE (job_id, jd_hash, schema_version, parser_version);

CREATE INDEX IF NOT EXISTS idx_ats_jd_structured_job_id ON public.ats_jd_structured(job_id);
CREATE INDEX IF NOT EXISTS idx_ats_jd_structured_status ON public.ats_jd_structured(status);

ALTER TABLE public.ats_jd_structured ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE tablename = 'ats_jd_structured' AND policyname = 'anon_insert_ats_jd_structured'
    ) THEN
        CREATE POLICY anon_insert_ats_jd_structured ON public.ats_jd_structured FOR INSERT TO anon WITH CHECK (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE tablename = 'ats_jd_structured' AND policyname = 'anon_select_ats_jd_structured'
    ) THEN
        CREATE POLICY anon_select_ats_jd_structured ON public.ats_jd_structured FOR SELECT TO anon USING (true);
    END IF;
END $$;
