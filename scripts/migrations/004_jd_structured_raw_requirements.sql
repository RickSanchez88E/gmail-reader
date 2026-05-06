-- Migration 004: Add raw requirement columns for parser_version=2
-- Adds raw categorized requirement fields to the main tables.
-- Both jobs.jd_structured (primary) and public.ats_jd_structured (backup) are updated.

-- 1. Primary table: jobs.jd_structured
ALTER TABLE jobs.jd_structured
    ADD COLUMN IF NOT EXISTS raw_required_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_preferred_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_education_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_soft_skill_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_domain_requirements TEXT[] DEFAULT '{}';

-- 2. Backup table: public.ats_jd_structured (kept for compatibility)
ALTER TABLE public.ats_jd_structured
    ADD COLUMN IF NOT EXISTS raw_required_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_preferred_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_education_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_soft_skill_requirements TEXT[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS raw_domain_requirements TEXT[] DEFAULT '{}';
