"""QuickScorer — cheap keyword-only scorer for iterative refinement rounds.

Uses ONLY QuickFeatureExtractor (CPU string matching, zero ML imports).
Returns valid PlatformScore with platform=QUICK_PROXY.
"""

from __future__ import annotations

from ats_score.quick_features import QuickFeatureCache, QuickFeatureExtractor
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

QUICK_CONFIG = ScorerConfig(
    scorer_version="1.0.0",
    weights={"keyword": 1.0},
    thresholds={
        "min_keyword_coverage": 0.50,
        "high_risk_coverage": 0.20,
    },
    risk_rules={"keyword_gap": True},
    risk_severity_map={"keyword_gap": "high"},
    model_versions={},
)


class QuickScorer:
    """Keyword-only scorer for fast refinement feedback.

    Does NOT import sentence_transformers, bm25s, or numpy.
    Uses only QuickFeatureExtractor (case-insensitive substring matching).
    """

    def __init__(self, cache_dir: str | None = None):
        self._extractor = QuickFeatureExtractor()
        self._cache = QuickFeatureCache(cache_dir=cache_dir)

    def score(
        self, resume: Resume, jd: JobDescription, use_cache: bool = True
    ) -> PlatformScore:
        if use_cache:
            features = self._cache.get_or_compute(resume, jd, self._extractor)
        else:
            features = self._extractor.extract(resume, jd)

        # Weighted fusion: 0.70 required + 0.30 preferred
        raw_score = (
            0.70 * features.required_coverage
            + 0.30 * features.preferred_coverage
        ) * 100
        final_score = round(max(0.0, min(100.0, raw_score)), 2)

        # Risk flags: keyword_gap only
        risk_flags: list[RiskFlag] = []
        threshold = QUICK_CONFIG.thresholds["min_keyword_coverage"]
        total_req = len(features.matched_required) + len(features.unmatched_required)
        total_pref = len(features.matched_preferred) + len(features.unmatched_preferred)

        if total_req > 0 and features.required_coverage < threshold:
            risk_flags.append(
                RiskFlag(
                    code="keyword_gap",
                    severity=QUICK_CONFIG.risk_severity_map["keyword_gap"],
                    detail=(
                        f"Required keyword coverage {features.required_coverage:.2f} "
                        f"below threshold {threshold}"
                    ),
                )
            )

        # Evidence
        matched_evidence = [
            MatchedEvidence(
                category="skill",
                jd_term=k,
                resume_term=k,
                match_type="exact",
            )
            for k in features.matched_required + features.matched_preferred
        ]

        missing_evidence = [
            MissingEvidence(category="required_skill", jd_term=k)
            for k in features.unmatched_required
        ] + [
            MissingEvidence(category="preferred_skill", jd_term=k)
            for k in features.unmatched_preferred
        ]

        keyword_score = round(
            (features.required_coverage + features.preferred_coverage) / 2, 4
        )

        return PlatformScore(
            platform=Platform.QUICK_PROXY,
            final_score=final_score,
            layers={
                "keyword": LayerScore(
                    score=keyword_score,
                    details={
                        "required_coverage": features.required_coverage,
                        "preferred_coverage": features.preferred_coverage,
                        "matched_required": len(features.matched_required),
                        "total_required": total_req,
                        "matched_preferred": len(features.matched_preferred),
                        "total_preferred": total_pref,
                    },
                )
            },
            risk_flags=risk_flags,
            matched_evidence=matched_evidence,
            missing_evidence=missing_evidence,
            config=QUICK_CONFIG,
        )
