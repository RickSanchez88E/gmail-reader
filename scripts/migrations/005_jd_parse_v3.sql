-- Migration 005: JD Parse v3 — taxonomy-anchored extraction tables
-- Creates 4 new tables. Existing jd_structured and ats_jd_structured are untouched.
-- NOTE: Requires pgvector extension. Run: CREATE EXTENSION IF NOT EXISTS vector;

-- 1. skill_ontology
CREATE TABLE IF NOT EXISTS jobs.skill_ontology (
    skill_id        TEXT NOT NULL,
    source          TEXT NOT NULL CHECK (source IN ('esco', 'onet', 'local')),
    source_uri      TEXT,
    preferred_label TEXT NOT NULL,
    alt_labels      TEXT[] DEFAULT '{}',
    description     TEXT DEFAULT '',
    embedding       vector(384),
    parent_ids      TEXT[] DEFAULT '{}',
    source_version  TEXT NOT NULL,
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (skill_id, source_version)
);
CREATE INDEX IF NOT EXISTS idx_skill_ontology_active ON jobs.skill_ontology(is_active) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_skill_ontology_source ON jobs.skill_ontology(source);

-- 2. skill_candidates
CREATE TABLE IF NOT EXISTS jobs.skill_candidates (
    candidate_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    surface_forms           TEXT[] DEFAULT '{}',
    normalized_form         TEXT NOT NULL,
    embedding               vector(384),
    evidence_count          INT DEFAULT 0,
    distinct_jd_count       INT DEFAULT 0,
    distinct_company_count  INT DEFAULT 0,
    first_seen_at           TIMESTAMPTZ DEFAULT now(),
    last_seen_at            TIMESTAMPTZ DEFAULT now(),
    status                  TEXT DEFAULT 'candidate' CHECK (status IN ('candidate','approved_pending_review','approved','alias_of','rejected')),
    alias_of_skill_id       TEXT,
    promoted_to_skill_id    TEXT,
    possible_duplicates     JSONB DEFAULT '[]',
    llm_self_judge          JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_skill_candidates_normalized ON jobs.skill_candidates(normalized_form);
CREATE INDEX IF NOT EXISTS idx_skill_candidates_status ON jobs.skill_candidates(status);

-- 3. skill_candidate_observations
CREATE TABLE IF NOT EXISTS jobs.skill_candidate_observations (
    candidate_id    UUID NOT NULL,
    job_id          UUID NOT NULL,
    company_id      UUID,
    evidence_hash   TEXT NOT NULL,
    evidence_span   TEXT NOT NULL,
    section_label   TEXT,
    observed_at     TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (candidate_id, job_id, evidence_hash)
);
CREATE INDEX IF NOT EXISTS idx_skill_candidate_obs_job ON jobs.skill_candidate_observations(job_id);

-- 4. jd_skills_v3
CREATE TABLE IF NOT EXISTS jobs.jd_skills_v3 (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id                  UUID NOT NULL,
    attempt_count           INT NOT NULL DEFAULT 1,
    last_attempted_at       TIMESTAMPTZ DEFAULT now(),
    required_skill_ids      TEXT[] DEFAULT '{}',
    preferred_skill_ids     TEXT[] DEFAULT '{}',
    required_candidate_ids  UUID[] DEFAULT '{}',
    preferred_candidate_ids UUID[] DEFAULT '{}',
    min_years_experience    INT,
    education_level         TEXT,
    jd_hash                 TEXT NOT NULL,
    qa_report               JSONB DEFAULT '{}',
    status                  TEXT DEFAULT 'ok' CHECK (status IN ('ok','ok_with_warnings','partial','failed_qa','failed_schema','failed_endpoint')),
    error_detail            JSONB DEFAULT '{}',
    ontology_version        TEXT DEFAULT '',
    selector_model          TEXT DEFAULT '',
    embedder_model          TEXT DEFAULT '',
    qa_config_version       TEXT DEFAULT '',
    selector_config_version TEXT DEFAULT '',
    created_at              TIMESTAMPTZ DEFAULT now(),
    UNIQUE (job_id, attempt_count)
);
CREATE INDEX IF NOT EXISTS idx_jd_skills_v3_job_id ON jobs.jd_skills_v3(job_id);
CREATE INDEX IF NOT EXISTS idx_jd_skills_v3_status ON jobs.jd_skills_v3(status);

-- 5. RLS policies
ALTER TABLE jobs.skill_ontology ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs.skill_candidates ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs.skill_candidate_observations ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs.jd_skills_v3 ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'skill_ontology' AND policyname = 'anon_all_skill_ontology') THEN
        CREATE POLICY anon_all_skill_ontology ON jobs.skill_ontology FOR ALL TO anon USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'skill_candidates' AND policyname = 'anon_all_skill_candidates') THEN
        CREATE POLICY anon_all_skill_candidates ON jobs.skill_candidates FOR ALL TO anon USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'skill_candidate_observations' AND policyname = 'anon_all_skill_candidate_observations') THEN
        CREATE POLICY anon_all_skill_candidate_observations ON jobs.skill_candidate_observations FOR ALL TO anon USING (true) WITH CHECK (true);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'jd_skills_v3' AND policyname = 'anon_all_jd_skills_v3') THEN
        CREATE POLICY anon_all_jd_skills_v3 ON jobs.jd_skills_v3 FOR ALL TO anon USING (true) WITH CHECK (true);
    END IF;
END $$;
