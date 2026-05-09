from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING

from ats_score.layers.jobtitle import JobTitleLayer
from ats_score.layers.keyword import ChunkedKeywordScorer
from ats_score.layers.risk import (
    detect_education_mismatch,
    detect_experience_gap,
    detect_keyword_gap,
    detect_keyword_stuffing,
    detect_missing_critical_skills,
    detect_title_mismatch,
)
from ats_score.layers.section import SectionLayer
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

GREENHOUSE_CONFIG = ScorerConfig(
    scorer_version="1.1.0",
    weights={
        "section_skills": 0.14,
        "section_experience": 0.17,
        "section_projects": 0.10,
        "section_education": 0.04,
        "semantic": 0.30,
        "title": 0.15,
    },
    thresholds={
        "min_keyword_coverage": 0.65,
        "high_risk_coverage": 0.30,
        "critical_skill_coverage_cap": 0.30,
        "missing_section_penalty": 3.0,
        "missing_section_penalty_cap": 10.0,
        "min_title_score": 0.4,
        "stuffing_density_threshold": 0.15,
        "experience_gap_years": 2,
    },
    risk_rules={
        "keyword_gap": True,
        "keyword_stuffing": True,
        "title_mismatch": True,
        "missing_critical_skills": True,
        "experience_gap": True,
        "education_mismatch": True,
    },
    risk_severity_map={
        "keyword_gap": "high",
        "missing_critical_skills": "high",
        "experience_gap": "high",
        "education_mismatch": "medium",
    },
    model_versions={
        "bge": "bge-base-en-v1.5",
        "jobbert": "v3",
    },
)


class GreenhouseScorer(PlatformScorer):
    config: ScorerConfig = GREENHOUSE_CONFIG

    def __init__(self, **overrides):
        if overrides:
            config_dict = dataclasses.asdict(GREENHOUSE_CONFIG)
            config_dict.update(overrides)
            self.config = ScorerConfig(**config_dict)
        self._section = SectionLayer()
        self._chunked = ChunkedKeywordScorer()
        self._semantic = SemanticLayer()
        self._jobtitle = JobTitleLayer()

    @property
    def platform(self) -> Platform:
        return Platform.GREENHOUSE_SCORECARD

    def score(
        self,
        resume: Resume,
        jd: JobDescription,
        features: PairwiseFeatures | None = None,
    ) -> PlatformScore:
        # 1-2. Section split
        if features is not None:
            resume_sections = features.resume_sections
            jd_sections = features.jd_sections
            section_scores = {
                f"section_{k}": v
                for k, v in features.bm25_section_scores.items()
                if v > 0
            }
            semantic_score = features.semantic_similarity
            title_score = features.title_similarity
            resume_titles = resume.job_titles or []
            required_coverage = features.keyword_overlap_required
            matched_required_raw = features.matched_required
            matched_preferred_raw = features.matched_preferred
            unmatched_required_raw = features.unmatched_required
            unmatched_preferred_raw = features.unmatched_preferred
        else:
            resume_sections = self._section.split(resume.raw_text)
            jd_sections = self._section.split(jd.raw_text)
            if not jd_sections:
                jd_sections = {"experience": jd.raw_text}

            # 3. Per-section BM25 scores
            section_scores = {}
            query_sections_for_scoring = {}
            for section_name in self._section.SECTION_PATTERNS:
                if section_name in jd_sections:
                    query_sections_for_scoring[section_name] = jd_sections[section_name]

            if query_sections_for_scoring:
                raw_section_scores = self._chunked.score_sections(
                    resume_sections, query_sections_for_scoring
                )
                section_scores = {
                    f"section_{k}": v
                    for k, v in raw_section_scores.items()
                    if v > 0
                }

            # 4-5. Semantic and title
            sem_obj = self._semantic.score(resume.raw_text, jd.raw_text)
            semantic_score = sem_obj.score
            resume_titles = resume.job_titles or []
            jt_obj = self._jobtitle.score(resume_titles, jd.job_title)
            title_score = jt_obj.score
            # Compute keyword coverage from scratch
            required_kw = list(jd.required_skills)
            preferred_kw = list(jd.preferred_skills)
            resume_lower = resume.raw_text.lower()
            matched_required_raw = [k for k in required_kw if k.lower() in resume_lower]
            matched_preferred_raw = [k for k in preferred_kw if k.lower() in resume_lower]
            unmatched_required_raw = [k for k in required_kw if k.lower() not in resume_lower]
            unmatched_preferred_raw = [k for k in preferred_kw if k.lower() not in resume_lower]
            total_req = len(required_kw)
            required_coverage = len(matched_required_raw) / total_req if total_req > 0 else 0.0

        # 6. Build layers dict
        layers: dict[str, float] = {"semantic": semantic_score}
        layers.update(section_scores)
        if resume_titles and jd.job_title.strip() and title_score > 0:
            layers["title"] = title_score

        # 7-8. Weighted fusion → calibration v1.1
        fusion = self._weighted_average_available(layers, self.config.weights)
        final_score = round(max(0.0, min(100.0, fusion * 100)), 2)

        # Compute required keyword coverage for cap / penalty
        required_kw = list(jd.required_skills)
        preferred_kw = list(jd.preferred_skills)
        total_req = len(required_kw)

        if features is None:
            resume_lower = resume.raw_text.lower()
            required_coverage = len(matched_required_raw) / total_req if total_req > 0 else 0.0
        # else: required_coverage already set from features.keyword_overlap_required

        # critical_skill_coverage cap: if coverage < threshold, max score is 75
        cap_threshold = self.config.thresholds.get("critical_skill_coverage_cap", 0.30)
        if total_req > 0 and required_coverage < cap_threshold:
            final_score = min(final_score, 75.0)

        # Missing section penalty: -3 per key section (skills, experience), cap at -10
        penalty_per = self.config.thresholds.get("missing_section_penalty", 3.0)
        penalty_cap = self.config.thresholds.get("missing_section_penalty_cap", 10.0)
        key_sections = {"skills", "experience"}
        missing_count = sum(1 for s in key_sections if s not in resume_sections)
        if missing_count > 0:
            penalty = min(missing_count * penalty_per, penalty_cap)
            final_score = round(max(0.0, final_score - penalty), 2)

        # 9. Evidence
        matched_evidence: list[MatchedEvidence] = []
        missing_evidence: list[MissingEvidence] = []

        if features is not None:
            # Use pre-computed keyword lists for evidence
            for k in matched_required_raw:
                matched_evidence.append(
                    MatchedEvidence(category="skill", jd_term=k, resume_term=k, match_type="section", confidence=1.0)
                )
            for k in matched_preferred_raw:
                matched_evidence.append(
                    MatchedEvidence(category="skill", jd_term=k, resume_term=k, match_type="section", confidence=0.8)
                )
            for k in unmatched_required_raw:
                section = self._find_section_for_term(k.lower(), jd_sections)
                missing_evidence.append(
                    MissingEvidence(
                        category="required_skill", jd_term=k, section=section,
                        severity="high" if k.lower() in [s.lower() for s in required_kw[:5]] else "medium",
                    )
                )
            for k in unmatched_preferred_raw:
                missing_evidence.append(
                    MissingEvidence(category="preferred_skill", jd_term=k)
                )
        else:
            # Compute evidence from scratch
            resume_lower = resume.raw_text.lower()
            for section_name in resume_sections:
                section_text_lower = resume_sections[section_name].lower()
                for kw in required_kw:
                    if kw.lower() in section_text_lower:
                        matched_evidence.append(
                            MatchedEvidence(category="skill", jd_term=kw, resume_term=kw, match_type="section", confidence=1.0)
                        )
                for kw in preferred_kw:
                    if kw.lower() in section_text_lower:
                        matched_evidence.append(
                            MatchedEvidence(category="skill", jd_term=kw, resume_term=kw, match_type="section", confidence=0.8)
                        )

            matched_all = set(m.jd_term.lower() for m in matched_evidence)
            resume_skill_lower = [s.lower() for s in resume.skills]
            for kw in required_kw:
                if kw.lower() not in matched_all and kw.lower() not in resume_skill_lower:
                    section = self._find_section_for_term(kw.lower(), jd_sections)
                    missing_evidence.append(
                        MissingEvidence(
                            category="required_skill", jd_term=kw, section=section,
                            severity="high" if kw.lower() in [k.lower() for k in required_kw[:5]] else "medium",
                        )
                    )

        # Title match evidence
        if resume_titles and jd.job_title.strip() and title_score > 0:
            matched_evidence.append(
                MatchedEvidence(
                    category="title",
                    jd_term=jd.job_title,
                    resume_term=resume_titles[0],
                    match_type="semantic",
                    confidence=round(title_score, 4),
                )
            )

        # 10. Risk
        flags: list[RiskFlag] = []

        # Section coverage: flag sections in JD but missing from resume
        if features is not None:
            jd_section_names = features.jd_section_names
            resume_section_names = features.resume_section_names
        else:
            jd_section_names = self._section.detect_sections(jd.raw_text)
            resume_section_names = self._section.detect_sections(resume.raw_text)
        missing_sections = set(jd_section_names) - set(resume_section_names)
        for section_name in missing_sections:
            flags.append(
                RiskFlag(
                    code="missing_section",
                    severity="medium",
                    detail=f"JD has '{section_name}' section but resume does not",
                )
            )

        # Keyword gap
        if self.config.risk_rules.get("keyword_gap", False):
            flag = detect_keyword_gap(
                len(matched_required_raw),
                total_req,
                len(matched_preferred_raw),
                len(preferred_kw),
                self.config,
            )
            if flag:
                flags.append(flag)

        # Keyword stuffing
        if self.config.risk_rules.get("keyword_stuffing", False):
            flag = detect_keyword_stuffing(resume.raw_text, jd.raw_text, self.config)
            if flag:
                flags.append(flag)

        # Experience gap
        if self.config.risk_rules.get("experience_gap", False):
            resume_exp_text = resume_sections.get("experience", resume.raw_text)
            jd_exp_text = jd_sections.get("experience", jd.raw_text)
            resume_years = self._extract_years(resume_exp_text)
            jd_years = self._extract_years(jd_exp_text)
            flag = detect_experience_gap(jd_years, resume_years, self.config)
            if flag:
                flags.append(flag)

        # Education mismatch
        if self.config.risk_rules.get("education_mismatch", False):
            resume_edu_text = resume_sections.get("education", resume.raw_text)
            jd_edu_text = jd_sections.get("education", jd.raw_text)
            jd_degree = self._extract_degree_level(jd_edu_text)
            resume_degree = self._extract_degree_level(resume_edu_text)
            flag = detect_education_mismatch(jd_degree, resume_degree, self.config)
            if flag:
                flags.append(flag)

        # Title mismatch
        if self.config.risk_rules.get("title_mismatch", False):
            flag = detect_title_mismatch(title_score, self.config)
            if flag:
                flags.append(flag)

        # Missing critical skills
        if self.config.risk_rules.get("missing_critical_skills", False):
            result = detect_missing_critical_skills(missing_evidence, self.config, max_flags=5)
            if result:
                flags.extend(result)

        # Insufficient data
        if final_score == 0.0 and semantic_score == 0 and title_score == 0:
            flags.append(
                RiskFlag(
                    code="insufficient_data",
                    severity="low",
                    detail="no scoring data available",
                )
            )

        # Build layer scores for output
        layer_scores: dict[str, LayerScore] = {
            "semantic": LayerScore(score=round(semantic_score, 4), details={})
        }
        for section_key, section_score in section_scores.items():
            layer_scores[section_key] = LayerScore(
                score=round(section_score, 4), details={}
            )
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

    @staticmethod
    def _extract_years(text: str) -> int | None:
        """Extract years of experience from text heuristically."""
        years_match = re.search(
            r"(\d+)\+?\s*(?:years?\s*(?:of)?\s*experience|yrs?\s*exp)",
            text,
            re.IGNORECASE,
        )
        if years_match:
            return int(years_match.group(1))
        # Try date range patterns: "2020-2024" = 4 years
        date_ranges = re.findall(
            r"(?:19|20)\d{2}\s*(?:-|–|to)\s*(?:(?:19|20)\d{2}|present|current)",
            text,
            re.IGNORECASE,
        )
        if date_ranges:
            total = 0
            for dr in date_ranges:
                parts = re.findall(r"(?:19|20)\d{2}", dr)
                if len(parts) == 2:
                    total += int(parts[1]) - int(parts[0])
            if total > 0:
                return total
        return None

    @staticmethod
    def _extract_degree_level(text: str) -> str | None:
        """Extract highest degree level from text."""
        text_lower = text.lower()
        if re.search(r"ph\.?d\.?|doctorate|doctoral", text_lower):
            return "phd"
        if re.search(r"master['’]?s?|ms\b|m\.s\.|mba", text_lower):
            return "master"
        if re.search(r"bachelor['’]?s?|bs\b|b\.s\.|ba\b|b\.a\.|undergraduate", text_lower):
            return "bachelor"
        if re.search(r"associate['’]?s?|a\.?a\.?s?\b", text_lower):
            return "associate"
        if re.search(r"high\s*school|ged", text_lower):
            return "high_school"
        return None

    @staticmethod
    def _find_section_for_term(
        term: str, jd_sections: dict[str, str]
    ) -> str | None:
        """Find which JD section a keyword belongs to."""
        for section_name, section_text in jd_sections.items():
            if term in section_text.lower():
                return section_name
        return None

    @staticmethod
    def _weighted_average_available(
        layers: dict[str, float],
        weights: dict[str, float],
    ) -> float:
        from ats_score.platforms.base import weighted_average_available as waa

        return waa(layers, weights)


from ats_score.platforms.registry import register  # noqa: E402

register(Platform.GREENHOUSE_SCORECARD, GreenhouseScorer)
