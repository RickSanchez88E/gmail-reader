-- Migration 002: JD Structured Parsing
-- Creates the jd_structured table and adds jd_structured_id / scorer_input_source to ats_scores.

-- 1. Create jd_structured table
CREATE TABLE IF NOT EXISTS public.jd_structured (
    id UUID PRIMARY KEY,
    job_id UUID NOT NULL,
    job_title TEXT DEFAULT '',
    required_skills TEXT[] DEFAULT '{}',
    preferred_skills TEXT[] DEFAULT '{}',
    min_years_experience INTEGER,
    education_level TEXT,
    jd_raw TEXT NOT NULL,
    jd_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    error_detail TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(job_id, jd_hash)
);

-- 2. Add columns to ats_scores
ALTER TABLE public.ats_scores
    ADD COLUMN IF NOT EXISTS jd_structured_id UUID REFERENCES public.jd_structured(id),
    ADD COLUMN IF NOT EXISTS scorer_input_source TEXT DEFAULT 'jd_structured';

-- 3. Create index for fast lookups
CREATE INDEX IF NOT EXISTS idx_jd_structured_job_id ON public.jd_structured(job_id);
CREATE INDEX IF NOT EXISTS idx_jd_structured_status ON public.jd_structured(status);
CREATE INDEX IF NOT EXISTS idx_ats_scores_scorer_input_source ON public.ats_scores(scorer_input_source);

-- 4. RLS: enable and grant anon access
ALTER TABLE public.jd_structured ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE tablename = 'jd_structured' AND policyname = 'anon_insert_jd_structured'
    ) THEN
        CREATE POLICY anon_insert_jd_structured ON public.jd_structured FOR INSERT TO anon WITH CHECK (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE tablename = 'jd_structured' AND policyname = 'anon_select_jd_structured'
    ) THEN
        CREATE POLICY anon_select_jd_structured ON public.jd_structured FOR SELECT TO anon USING (true);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies WHERE tablename = 'jd_structured' AND policyname = 'anon_update_jd_structured'
    ) THEN
        CREATE POLICY anon_update_jd_structured ON public.jd_structured FOR UPDATE TO anon USING (true) WITH CHECK (true);
    END IF;
END $$;
