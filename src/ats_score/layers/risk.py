from __future__ import annotations

from collections import Counter

from ats_score.schemas import MissingEvidence, RiskFlag, ScorerConfig

_STOPWORDS = {
    "the", "a", "an", "in", "of", "to", "for", "and", "or", "with", "is", "are", "be",
    "will", "you", "we", "our", "have", "has", "this", "that", "these", "those", "on",
    "at", "by", "as", "from", "it", "its", "about", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "not", "only", "own", "same", "so", "then",
    "too", "very", "just", "but", "if", "while", "also", "up", "out", "per", "etc",
}

_DEGREE_HIERARCHY = ["high_school", "associate", "bachelor", "master", "phd"]


def detect_keyword_gap(
    matched_required: int,
    total_required: int,
    matched_preferred: int,  # reserved for preferred-coverage risk rules
    total_preferred: int,    # reserved for preferred-coverage risk rules
    config: ScorerConfig,
) -> RiskFlag | None:
    """Taleo / Greenhouse: JD required keyword coverage below threshold."""
    _ = matched_preferred, total_preferred  # API parity; preferred-gap not flagged in MVP
    if total_required == 0:
        return None

    coverage = matched_required / total_required
    min_coverage: float = config.thresholds.get("min_keyword_coverage", 0.65)
    high_risk_coverage: float = config.thresholds.get("high_risk_coverage", 0.30)

    if coverage < high_risk_coverage:
        return RiskFlag(
            code="keyword_gap",
            severity="high",
            detail=f"coverage={coverage:.2f}",
        )
    if coverage < min_coverage:
        return RiskFlag(
            code="keyword_gap",
            severity="medium",
            detail=f"coverage={coverage:.2f}",
        )
    return None


def detect_keyword_stuffing(
    resume_text: str,
    jd_text: str,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Workday / Greenhouse: unnatural term repetition density."""
    stuffing_threshold: float = config.thresholds.get("stuffing_density_threshold", 0.15)

    jd_tokens = [
        tok.lower()
        for tok in jd_text.split()
        if len(tok) >= 3 and tok.lower() not in _STOPWORDS
    ]
    if not jd_tokens:
        return None

    freq = Counter(jd_tokens)
    top_jd_tokens = [tok for tok, _ in freq.most_common(20)]

    resume_lower = resume_text.lower()
    stuffed_count = sum(
        1 for tok in top_jd_tokens if resume_lower.count(tok) > 3
    )
    density = stuffed_count / len(top_jd_tokens)

    if density > stuffing_threshold:
        return RiskFlag(
            code="keyword_stuffing",
            severity="medium",
            detail=f"density={density:.2f}",
        )
    return None


def detect_title_mismatch(
    title_score: float,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Workday / Greenhouse: job title similarity too low."""
    min_title_score: float = config.thresholds.get("min_title_score", 0.4)

    if title_score < min_title_score:
        return RiskFlag(
            code="title_mismatch",
            severity="medium",
            detail=f"score={title_score:.3f}",
        )
    return None


def detect_missing_critical_skills(
    missing: list[MissingEvidence],
    config: ScorerConfig,
    max_flags: int | None = None,
) -> list[RiskFlag]:
    """Workday / Greenhouse: JD required skills absent from resume.

    Returns one RiskFlag per missing required skill (category == "required_skill").
    Callers use flags.extend(result), not flags.append(result).
    When max_flags is set, limits per-skill flags to max_flags and appends a
    summary flag if more skills are missing.
    """
    severity: str = config.risk_severity_map.get("missing_critical_skills", "high")
    required_missing = [item for item in missing if item.category == "required_skill"]
    if not required_missing:
        return []

    flags: list[RiskFlag] = []
    if max_flags is not None and len(required_missing) > max_flags:
        for item in required_missing[:max_flags]:
            flags.append(
                RiskFlag(
                    code="missing_critical_skills",
                    severity=severity,  # type: ignore[arg-type]
                    detail=f"missing: {item.jd_term}",
                )
            )
        remainder = len(required_missing) - max_flags
        flags.append(
            RiskFlag(
                code="missing_critical_skills",
                severity="low",
                detail=f"... and {remainder} more missing skills (see missing_evidence)",
            )
        )
    else:
        for item in required_missing:
            flags.append(
                RiskFlag(
                    code="missing_critical_skills",
                    severity=severity,  # type: ignore[arg-type]
                    detail=f"missing: {item.jd_term}",
                )
            )
    return flags


def detect_experience_gap(
    jd_years: int | None,
    resume_years: int | None,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Greenhouse: experience years shortfall."""
    if jd_years is None or resume_years is None:
        return None

    gap_threshold: int = int(config.thresholds.get("experience_gap_years", 2))
    gap = jd_years - resume_years

    if gap > gap_threshold:
        return RiskFlag(
            code="experience_gap",
            severity="high",
            detail=f"gap={gap}yr",
        )
    if gap > 0:
        return RiskFlag(
            code="experience_gap",
            severity="medium",
            detail=f"gap={gap}yr",
        )
    return None


def detect_education_mismatch(
    jd_degree_level: str | None,
    resume_degree_level: str | None,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Greenhouse: degree/certification mismatch.

    Degree hierarchy (ascending): high_school < associate < bachelor < master < phd.
    """
    _ = config  # reserved for future configurable degree-level overrides
    if jd_degree_level is None or resume_degree_level is None:
        return None

    jd_idx = _DEGREE_HIERARCHY.index(jd_degree_level) if jd_degree_level in _DEGREE_HIERARCHY else 0
    resume_idx = _DEGREE_HIERARCHY.index(resume_degree_level) if resume_degree_level in _DEGREE_HIERARCHY else 0

    if resume_idx < jd_idx:
        return RiskFlag(
            code="education_mismatch",
            severity="medium",
            detail=f"jd={jd_degree_level}, resume={resume_degree_level}",
        )
    return None
