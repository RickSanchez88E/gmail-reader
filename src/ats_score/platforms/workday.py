from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING

from ats_score.layers.jobtitle import JobTitleLayer
from ats_score.layers.risk import (
    detect_keyword_stuffing,
    detect_missing_critical_skills,
    detect_title_mismatch,
)
from ats_score.layers.semantic import SemanticLayer
from ats_score.platforms.base import PlatformScorer
from ats_score.schemas import (
    JobDescription,
    LayerScore,
    MatchedEvidence,
    MissingEvidence,
    Platform,
    PlatformScore,
    Resume,
    RiskFlag,
    ScorerConfig,
)

if TYPE_CHECKING:
    from ats_score.pairwise_features import PairwiseFeatures

WORKDAY_CONFIG = ScorerConfig(
    scorer_version="1.1.0",
    weights={"skills": 0.25, "semantic": 0.50, "title": 0.25},
    thresholds={
        "min_title_score": 0.4,
        "stuffing_density_threshold": 0.15,
    },
    risk_rules={
        "keyword_stuffing": True,
        "title_mismatch": True,
        "missing_critical_skills": True,
    },
    risk_severity_map={"missing_critical_skills": "high"},
    model_versions={
        "bge": "bge-base-en-v1.5",
        "jobbert": "v3",
    },
)

_SKILL_ABBREVIATIONS: dict[str, str] = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "llm": "large language model",
    "ui": "user interface",
    "ux": "user experience",
    "api": "application programming interface",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "db": "database",
    "fe": "frontend",
    "be": "backend",
    "cicd": "continuous integration continuous deployment",
    "js": "javascript",
    "ts": "typescript",
}


class WorkdayScorer(PlatformScorer):
    config: ScorerConfig = WORKDAY_CONFIG

    def __init__(self, **overrides):
        if overrides:
            config_dict = dataclasses.asdict(WORKDAY_CONFIG)
            config_dict.update(overrides)
            self.config = ScorerConfig(**config_dict)
        self._semantic = SemanticLayer()
        self._jobtitle = JobTitleLayer()

    @property
    def platform(self) -> Platform:
        return Platform.WORKDAY_SEMANTIC

    def score(
        self,
        resume: Resume,
        jd: JobDescription,
        features: PairwiseFeatures | None = None,
    ) -> PlatformScore:
        # 1. Use structured skills
        jd_skills = jd.required_skills

        if features is not None:
            # Lightweight path: read pre-computed features directly
            skills_score = features.skills_jaccard
            semantic_score = features.semantic_similarity
            title_score = features.title_similarity
            resume_skills_text = resume.skills if resume.skills else features.resume_skills_normalized
            resume_titles = resume.job_titles or []
            # Evidence from pre-computed keyword lists
            matched_required = features.matched_required
            matched_preferred = features.matched_preferred
            unmatched_required = features.unmatched_required
            unmatched_preferred = features.unmatched_preferred
        else:
            # Original path: compute internally (backward compat)
            jd_normalized = [self._normalize_skill(s) for s in jd_skills]
            resume_skills_text = resume.skills if resume.skills else self._extract_skills_from_text(resume.raw_text)
            resume_normalized = [self._normalize_skill(s) for s in resume_skills_text]
            skills_score = self._jaccard_weighted(set(resume_normalized), set(jd_normalized))
            sem = self._semantic.score(resume.raw_text, jd.raw_text)
            semantic_score = sem.score
            resume_titles = resume.job_titles or []
            jt = self._jobtitle.score(resume_titles, jd.job_title)
            title_score_raw = jt.score
            # Evidence from scratch
            matched_required = []
            unmatched_required = []
            matched_preferred = []
            unmatched_preferred = []
            resume_skill_set = set(s.lower() for s in resume_skills_text)
            for jd_skill in jd_skills:
                if jd_skill.lower() in resume_skill_set or self._normalize_skill(jd_skill) in set(
                    r.lower() for r in resume_skills_text
                ):
                    matched_required.append(jd_skill)
                else:
                    unmatched_required.append(jd_skill)
            title_score = title_score_raw

        layers: dict[str, float] = {"semantic": semantic_score}
        if skills_score > 0:
            layers["skills"] = skills_score
        if resume_titles and jd.job_title.strip() and title_score > 0:
            layers["title"] = title_score

        # 7-8. Weighted fusion -> final
        fusion = self._weighted_average_available(layers, self.config.weights)
        final_score = round(max(0.0, min(100.0, fusion * 100)), 2)

        # 9. Evidence
        matched_evidence: list[MatchedEvidence] = []
        missing_evidence: list[MissingEvidence] = []

        if features is not None:
            # Use pre-computed matched/unmatched lists
            for k in matched_required + matched_preferred:
                matched_evidence.append(
                    MatchedEvidence(category="skill", jd_term=k, resume_term=k, match_type="exact")
                )
            for k in unmatched_required:
                missing_evidence.append(MissingEvidence(category="required_skill", jd_term=k))
            for k in unmatched_preferred:
                missing_evidence.append(MissingEvidence(category="preferred_skill", jd_term=k))
        else:
            # Compute evidence from scratch
            resume_skill_set = set(s.lower() for s in resume_skills_text)
            for jd_skill in jd_skills:
                if jd_skill.lower() in resume_skill_set or self._normalize_skill(jd_skill) in set(
                    r.lower() for r in resume_skills_text
                ):
                    matched_evidence.append(
                        MatchedEvidence(category="skill", jd_term=jd_skill, resume_term=jd_skill, match_type="normalized")
                    )
                else:
                    missing_evidence.append(MissingEvidence(category="required_skill", jd_term=jd_skill))

        # Title match evidence
        if resume_titles and jd.job_title.strip() and title_score > 0:
            matched_evidence.append(
                MatchedEvidence(
                    category="title",
                    jd_term=jd.job_title,
                    resume_term=resume_titles[0] if resume_titles else "",
                    match_type="semantic",
                    confidence=round(title_score, 4),
                )
            )

        # 10. Risk
        flags: list[RiskFlag] = []

        if self.config.risk_rules.get("keyword_stuffing", False):
            flag = detect_keyword_stuffing(resume.raw_text, jd.raw_text, self.config)
            if flag:
                flags.append(flag)

        if self.config.risk_rules.get("title_mismatch", False):
            flag = detect_title_mismatch(title_score, self.config)
            if flag:
                flags.append(flag)

        if self.config.risk_rules.get("missing_critical_skills", False):
            result = detect_missing_critical_skills(missing_evidence, self.config, max_flags=5)
            if result:
                flags.extend(result)

        # Safety: if no layers had data, flag insufficient_data
        if skills_score == 0 and semantic_score == 0 and title_score == 0:
            flags.append(
                RiskFlag(
                    code="insufficient_data",
                    severity="low",
                    detail="no layer produced a score",
                )
            )

        # Build LayerScore dict for output
        layer_scores: dict[str, LayerScore] = {}
        layer_scores["semantic"] = LayerScore(
            score=round(semantic_score, 4),
            details={"model": "bge-base-en-v1.5"},
        )
        if "skills" in layers:
            layer_scores["skills"] = LayerScore(score=round(skills_score, 4), details={})
        if "title" in layers:
            layer_scores["title"] = LayerScore(
                score=round(title_score, 4),
                details={"matched_title": features.best_matched_title if features else resume_titles[0] if resume_titles else ""},
            )

        return PlatformScore(
            platform=self.platform,
            final_score=final_score,
            layers=layer_scores,
            risk_flags=flags,
            matched_evidence=matched_evidence,
            missing_evidence=missing_evidence,
            config=self.config,
        )

    def _normalize_skill(self, skill: str) -> str:
        skill = skill.lower().strip().rstrip(".")
        # Expand abbreviations
        if skill in _SKILL_ABBREVIATIONS:
            return _SKILL_ABBREVIATIONS[skill]
        # Multi-word: check each word
        words = skill.split()
        if len(words) > 1:
            expanded = []
            for w in words:
                w_clean = w.strip().rstrip(".")
                if w_clean in _SKILL_ABBREVIATIONS:
                    expanded.append(_SKILL_ABBREVIATIONS[w_clean])
                else:
                    expanded.append(w_clean)
            return " ".join(expanded)
        return skill

    @staticmethod
    def _jaccard_weighted(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        intersection = a & b
        union = a | b
        return len(intersection) / len(union)

    @staticmethod
    def _extract_skills_from_text(text: str) -> list[str]:
        # Simple extraction: find capitalized multi-word tech terms, or comma-separated tokens
        # This is a lightweight fallback
        skill_tokens = re.findall(r"[A-Z][A-Za-z+#.]+", text)
        # Filter out very common non-skill words
        stop = {
            "The",
            "This",
            "That",
            "We",
            "Our",
            "I",
            "You",
            "They",
            "It",
            "Your",
            "My",
            "Job",
            "Title",
            "Position",
            "Role",
        }
        return [s.lower() for s in skill_tokens if s not in stop][:30]

    @staticmethod
    def _weighted_average_available(
        layers: dict[str, float],
        weights: dict[str, float],
    ) -> float:
        from ats_score.platforms.base import weighted_average_available as waa

        return waa(layers, weights)


from ats_score.platforms.registry import register  # noqa: E402

register(Platform.WORKDAY_SEMANTIC, WorkdayScorer)
