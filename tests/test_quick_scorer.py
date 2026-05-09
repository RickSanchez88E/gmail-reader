"""Tests for quick_scorer.py — refinement proxy scorer, zero ML imports."""

import pytest

from ats_score.schemas import JobDescription, Platform, PlatformScore, Resume


class TestQuickScorer:
    def test_returns_valid_platform_score(self):
        """QuickScorer returns a PlatformScore with valid structure."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer()
        resume = Resume(
            raw_text="Senior Python Developer with Django, AWS, PostgreSQL experience",
            job_titles=["Senior Python Developer"],
            skills=["Python", "Django", "AWS", "PostgreSQL"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Looking for Backend Engineer with Python, AWS, Docker skills",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=["PostgreSQL", "Kubernetes"],
        )

        result = scorer.score(resume, jd)

        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.QUICK_PROXY
        assert 0.0 <= result.final_score <= 100.0
        assert "keyword" in result.layers
        assert result.layers["keyword"].score > 0

    def test_score_zero_for_no_match(self):
        """Score is 0 when no keywords match."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer()
        resume = Resume(
            raw_text="Restaurant manager with menu planning skills",
            job_titles=["Restaurant Manager"],
            skills=["Menu Planning", "Food Safety"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Backend Engineer — Python, AWS required",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=["Kubernetes"],
        )

        result = scorer.score(resume, jd)

        assert result.final_score == 0.0
        assert result.layers["keyword"].score == 0.0

    def test_keyword_gap_flag_when_low_coverage(self):
        """Risk flag 'keyword_gap' raised when required coverage is low."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer()
        resume = Resume(
            raw_text="Python developer",
            job_titles=["Developer"],
            skills=["Python"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Senior role — Python, AWS, Docker, Kubernetes, Terraform required",
            job_title="Senior Engineer",
            required_skills=["Python", "AWS", "Docker", "Kubernetes", "Terraform"],
            preferred_skills=[],
        )

        result = scorer.score(resume, jd)

        risk_codes = [r.code for r in result.risk_flags]
        assert "keyword_gap" in risk_codes

    def test_evidence_includes_matched_and_missing(self):
        """Matched evidence and missing evidence from keyword overlap."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer()
        resume = Resume(
            raw_text="Python dev with AWS",
            job_titles=["Developer"],
            skills=["Python", "AWS"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Need Python, AWS, Docker",
            job_title="Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=[],
        )

        result = scorer.score(resume, jd)

        matched_terms = [e.jd_term for e in result.matched_evidence]
        missing_terms = [e.jd_term for e in result.missing_evidence]
        assert "Python" in matched_terms
        assert "AWS" in matched_terms
        assert "Docker" in missing_terms

    def test_no_ml_imports_in_module(self):
        """QuickScorer module must not import ML libraries."""
        import ast
        import sys

        # If the module was already imported, check its source
        module_path = "ats_score/quick_scorer.py"
        import ats_score.quick_scorer

        source_file = ats_score.quick_scorer.__file__
        with open(source_file) as f:
            source = f.read()

        tree = ast.parse(source)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module.split(".")[0])

        forbidden = {"sentence_transformers", "bm25s", "numpy", "torch", "transformers", "sklearn"}
        found_forbidden = forbidden & imports
        assert not found_forbidden, f"QuickScorer imports ML libraries: {found_forbidden}"

    def test_quick_scorer_uses_cache(self, tmp_path):
        """QuickScorer with cache returns consistent results."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer(cache_dir=str(tmp_path))
        resume = Resume(
            raw_text="Python dev with Django and AWS",
            job_titles=["Python Developer"],
            skills=["Python", "Django", "AWS"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Backend Engineer — Python, AWS required",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS"],
            preferred_skills=["Django"],
        )

        result1 = scorer.score(resume, jd)
        result2 = scorer.score(resume, jd)

        assert result1.final_score == result2.final_score
        assert result1.layers == result2.layers
