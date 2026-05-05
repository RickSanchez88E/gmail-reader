from __future__ import annotations

import pytest

from ats_score.layers.risk import (
    detect_education_mismatch,
    detect_experience_gap,
    detect_keyword_gap,
    detect_keyword_stuffing,
    detect_missing_critical_skills,
    detect_title_mismatch,
)
from ats_score.schemas import MissingEvidence, ScorerConfig


@pytest.fixture
def config():
    return ScorerConfig(
        scorer_version="1.0.0",
        weights={},
        thresholds={
            "min_keyword_coverage": 0.65,
            "high_risk_coverage": 0.30,
            "min_title_score": 0.4,
            "stuffing_density_threshold": 0.15,
            "experience_gap_years": 2,
        },
        risk_rules={},
        risk_severity_map={"missing_critical_skills": "high"},
        model_versions={},
    )


# ── detect_keyword_gap ──────────────────────────────────────────────────────


class TestDetectKeywordGap:
    def test_below_threshold_returns_medium_flag(self, config):
        """Coverage between high_risk_coverage and min_keyword_coverage → medium."""
        flag = detect_keyword_gap(5, 10, 0, 0, config)
        assert flag is not None
        assert flag.code == "keyword_gap"
        assert flag.severity == "medium"

    def test_high_risk_coverage_returns_high_flag(self, config):
        """Coverage below high_risk_coverage (0.30) → high severity."""
        flag = detect_keyword_gap(2, 10, 0, 0, config)
        assert flag is not None
        assert flag.code == "keyword_gap"
        assert flag.severity == "high"

    def test_edge_zero_coverage_returns_high_flag(self, config):
        """Zero matches → high severity."""
        flag = detect_keyword_gap(0, 10, 0, 0, config)
        assert flag is not None
        assert flag.severity == "high"

    def test_above_threshold_returns_none(self, config):
        """Coverage above min_keyword_coverage (0.65) → None."""
        flag = detect_keyword_gap(7, 10, 0, 0, config)
        assert flag is None

    def test_exactly_at_min_threshold_returns_none(self, config):
        """Exactly at 0.65 should NOT trigger."""
        flag = detect_keyword_gap(65, 100, 0, 0, config)
        assert flag is None

    def test_exactly_at_high_risk_threshold_returns_medium(self, config):
        """Exactly at 0.30 should trigger medium (below min but not below high_risk)."""
        flag = detect_keyword_gap(30, 100, 0, 0, config)
        assert flag is not None
        assert flag.severity == "medium"

    def test_total_required_zero_returns_none(self, config):
        """total_required == 0 → None (avoid division by zero)."""
        flag = detect_keyword_gap(5, 0, 0, 0, config)
        assert flag is None

    def test_detail_contains_coverage(self, config):
        """Detail should include the coverage ratio."""
        flag = detect_keyword_gap(5, 10, 0, 0, config)
        assert "coverage=" in flag.detail


# ── detect_keyword_stuffing ──────────────────────────────────────────────────


class TestDetectKeywordStuffing:
    def test_repeated_terms_triggers_flag(self, config):
        """Resume that repeats JD terms above threshold → flag."""
        resume = "python python python python " * 5
        jd = "python developer django aws sql"
        flag = detect_keyword_stuffing(resume, jd, config)
        assert flag is not None
        assert flag.code == "keyword_stuffing"

    def test_no_stuffing_returns_none(self, config):
        """Resume that does not repeat JD terms → None."""
        resume = "I have experience with python and django"
        jd = "python java cpp rust golang scala kotlin swift typescript"
        flag = detect_keyword_stuffing(resume, jd, config)
        assert flag is None

    def test_empty_jd_returns_none(self, config):
        """Empty JD text → None."""
        flag = detect_keyword_stuffing("python " * 20, "", config)
        assert flag is None

    def test_short_tokens_skipped(self, config):
        """Tokens shorter than 3 characters are not counted."""
        resume = "go go go go go " * 10
        jd = "go java python sql"
        flag = detect_keyword_stuffing(resume, jd, config)
        # "go" has length 2 → should be skipped entirely
        assert flag is None

    def test_empty_resume_returns_none(self, config):
        """Empty resume → None (no stuffing possible)."""
        flag = detect_keyword_stuffing("", "python java sql", config)
        assert flag is None

    def test_stopwords_excluded(self, config):
        """Common stopwords should not contribute to stuffing."""
        resume = "the the the the the and and and and and for for for for for"
        jd = "the and for with from"
        flag = detect_keyword_stuffing(resume, jd, config)
        assert flag is None


# ── detect_title_mismatch ────────────────────────────────────────────────────


class TestDetectTitleMismatch:
    def test_below_threshold_returns_flag(self, config):
        """title_score below min_title_score (0.4) → flag."""
        flag = detect_title_mismatch(0.2, config)
        assert flag is not None
        assert flag.code == "title_mismatch"

    def test_above_threshold_returns_none(self, config):
        """title_score >= threshold → None."""
        flag = detect_title_mismatch(0.8, config)
        assert flag is None

    def test_exactly_at_threshold_returns_none(self, config):
        """Exactly at 0.4 → None."""
        flag = detect_title_mismatch(0.4, config)
        assert flag is None

    def test_zero_score_returns_flag(self, config):
        """Zero score → flag."""
        flag = detect_title_mismatch(0.0, config)
        assert flag is not None

    def test_detail_contains_score(self, config):
        """Detail includes the score value."""
        flag = detect_title_mismatch(0.15, config)
        assert "score=" in flag.detail


# ── detect_missing_critical_skills ────────────────────────────────────────────


class TestDetectMissingCriticalSkills:
    def test_returns_list(self, config):
        """Returns a list (NOT None, NOT single item)."""
        result = detect_missing_critical_skills([], config)
        assert isinstance(result, list)

    def test_empty_input_returns_empty_list(self, config):
        """Empty missing evidence → empty list."""
        result = detect_missing_critical_skills([], config)
        assert result == []

    def test_one_flag_per_required_skill(self, config):
        """One RiskFlag per required_skill item."""
        missing = [
            MissingEvidence(category="required_skill", jd_term="python"),
            MissingEvidence(category="required_skill", jd_term="docker"),
            MissingEvidence(category="preferred_skill", jd_term="aws"),
        ]
        result = detect_missing_critical_skills(missing, config)
        assert len(result) == 2
        assert all(f.code == "missing_critical_skills" for f in result)
        assert any("python" in f.detail for f in result)
        assert any("docker" in f.detail for f in result)

    def test_non_required_skills_ignored(self, config):
        """Items with category != 'required_skill' are not flagged."""
        missing = [
            MissingEvidence(category="preferred_skill", jd_term="aws"),
            MissingEvidence(category="experience", jd_term="5 years"),
        ]
        result = detect_missing_critical_skills(missing, config)
        assert result == []

    def test_severity_from_config(self, config):
        """Severity should come from risk_severity_map."""
        missing = [MissingEvidence(category="required_skill", jd_term="kubernetes")]
        result = detect_missing_critical_skills(missing, config)
        assert len(result) == 1
        assert result[0].severity == "high"

    def test_max_flags_limits_output(self, config):
        """max_flags caps individual flags and adds a summary."""
        missing = [
            MissingEvidence(category="required_skill", jd_term=f"skill{i}")
            for i in range(10)
        ]
        result = detect_missing_critical_skills(missing, config, max_flags=3)
        assert len(result) == 4  # 3 individual + 1 summary
        assert result[0].code == "missing_critical_skills"
        assert "skill0" in result[0].detail
        assert "skill1" in result[1].detail
        assert "skill2" in result[2].detail
        assert "and 7 more" in result[3].detail
        assert result[3].severity == "low"

    def test_max_flags_no_summary_when_below_limit(self, config):
        """When count ≤ max_flags, no summary flag needed."""
        missing = [
            MissingEvidence(category="required_skill", jd_term="python"),
            MissingEvidence(category="required_skill", jd_term="docker"),
        ]
        result = detect_missing_critical_skills(missing, config, max_flags=5)
        assert len(result) == 2
        assert all("..." not in r.detail for r in result)

    def test_max_flags_none_returns_all(self, config):
        """When max_flags is None, no cap applied."""
        missing = [
            MissingEvidence(category="required_skill", jd_term=f"skill{i}")
            for i in range(10)
        ]
        result = detect_missing_critical_skills(missing, config, max_flags=None)
        assert len(result) == 10


# ── detect_experience_gap ────────────────────────────────────────────────────


class TestDetectExperienceGap:
    def test_large_gap_returns_high_severity(self, config):
        """gap > experience_gap_years (2) → high severity."""
        flag = detect_experience_gap(8, 3, config)
        assert flag is not None
        assert flag.code == "experience_gap"
        assert flag.severity == "high"

    def test_small_gap_returns_medium_severity(self, config):
        """gap > 0 but <= threshold → medium severity."""
        flag = detect_experience_gap(5, 4, config)
        assert flag is not None
        assert flag.severity == "medium"

    def test_no_gap_returns_none(self, config):
        """resume_years >= jd_years → None."""
        flag = detect_experience_gap(5, 7, config)
        assert flag is None

    def test_equal_experience_returns_none(self, config):
        """Equal years → None."""
        flag = detect_experience_gap(5, 5, config)
        assert flag is None

    def test_none_jd_years_returns_none(self, config):
        """jd_years is None → None."""
        flag = detect_experience_gap(None, 5, config)
        assert flag is None

    def test_none_resume_years_returns_none(self, config):
        """resume_years is None → None."""
        flag = detect_experience_gap(5, None, config)
        assert flag is None

    def test_both_none_returns_none(self, config):
        """Both None → None."""
        flag = detect_experience_gap(None, None, config)
        assert flag is None

    def test_gap_exactly_at_threshold_returns_medium(self, config):
        """gap exactly at threshold (2) → medium (not high)."""
        flag = detect_experience_gap(5, 3, config)
        assert flag is not None
        assert flag.severity == "medium"

    def test_gap_one_above_threshold_returns_high(self, config):
        """gap exceeds threshold by 1 → high."""
        flag = detect_experience_gap(6, 3, config)
        assert flag is not None
        assert flag.severity == "high"

    def test_detail_contains_gap_value(self, config):
        """Detail includes gap value."""
        flag = detect_experience_gap(8, 3, config)
        assert "gap=" in flag.detail
        assert "5yr" in flag.detail


# ── detect_education_mismatch ────────────────────────────────────────────────


class TestDetectEducationMismatch:
    def test_resume_below_jd_returns_flag(self, config):
        """Resume level < JD level → flag returned."""
        flag = detect_education_mismatch("master", "bachelor", config)
        assert flag is not None
        assert flag.code == "education_mismatch"

    def test_resume_equals_jd_returns_none(self, config):
        """Resume level == JD level → None."""
        flag = detect_education_mismatch("bachelor", "bachelor", config)
        assert flag is None

    def test_resume_above_jd_returns_none(self, config):
        """Resume level > JD level → None."""
        flag = detect_education_mismatch("bachelor", "master", config)
        assert flag is None

    def test_none_jd_degree_returns_none(self, config):
        """jd_degree_level is None → None."""
        flag = detect_education_mismatch(None, "bachelor", config)
        assert flag is None

    def test_none_resume_degree_returns_none(self, config):
        """resume_degree_level is None → None."""
        flag = detect_education_mismatch("bachelor", None, config)
        assert flag is None

    def test_both_none_returns_none(self, config):
        """Both None → None."""
        flag = detect_education_mismatch(None, None, config)
        assert flag is None

    def test_detail_contains_degree_levels(self, config):
        """Detail includes JD and resume degree levels."""
        flag = detect_education_mismatch("phd", "bachelor", config)
        assert "jd=phd" in flag.detail
        assert "resume=bachelor" in flag.detail

    def test_high_school_vs_phd_returns_flag(self, config):
        """Widest gap in hierarchy → mismatch flag."""
        flag = detect_education_mismatch("phd", "high_school", config)
        assert flag is not None
        assert flag.severity == "medium"
