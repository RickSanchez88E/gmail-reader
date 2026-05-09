from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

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
from ats_score.platforms.base import PlatformScorer
from ats_score.layers.keyword import ChunkedKeywordScorer
from ats_score.layers.risk import detect_keyword_gap

if TYPE_CHECKING:
    from ats_score.pairwise_features import PairwiseFeatures

TALEO_CONFIG = ScorerConfig(
    scorer_version="1.1.0",
    weights={"required": 0.70, "preferred": 0.20, "bm25_chunk": 0.10},
    thresholds={
        "min_keyword_coverage": 0.50,
        "high_risk_coverage": 0.20,
    },
    risk_rules={"keyword_gap": True},
    risk_severity_map={"keyword_gap": "high"},
    model_versions={},
)


class TaleoScorer(PlatformScorer):
    config: ScorerConfig = TALEO_CONFIG

    def __init__(self, **overrides):
        if overrides:
            config_dict = dataclasses.asdict(TALEO_CONFIG)
            config_dict.update(overrides)
            self.config = ScorerConfig(**config_dict)
        self._chunked = ChunkedKeywordScorer()

    @property
    def platform(self) -> Platform:
        return Platform.TALEO_LEGACY

    def score(
        self,
        resume: Resume,
        jd: JobDescription,
        features: PairwiseFeatures | None = None,
    ) -> PlatformScore:
        required_keywords = list(jd.required_skills)
        preferred_keywords = list(jd.preferred_skills)

        if features is not None:
            # Lightweight path: read pre-computed features directly
            required_coverage = features.keyword_overlap_required
            preferred_coverage = features.keyword_overlap_preferred
            bm25_chunk_score = features.bm25_chunk_score
            matched_required = features.matched_required
            unmatched_required = features.unmatched_required
            matched_preferred = features.matched_preferred
            unmatched_preferred = features.unmatched_preferred
            total_required = len(required_keywords)
            total_preferred = len(preferred_keywords)
        else:
            # Original path: compute internally (backward compat)
            resume_chunks = self._split_chunks(resume.raw_text)
            bm25_chunk_score = self._chunked.score_chunks(resume_chunks, jd.raw_text)
            matched_required, unmatched_required = self._match_keywords(required_keywords, resume.raw_text)
            matched_preferred, unmatched_preferred = self._match_keywords(preferred_keywords, resume.raw_text)
            total_required = len(required_keywords)
            total_preferred = len(preferred_keywords)
            required_coverage = len(matched_required) / total_required if total_required > 0 else 0.0
            preferred_coverage = len(matched_preferred) / total_preferred if total_preferred > 0 else 0.0

        # Step 7: final score
        raw_score = (
            0.70 * required_coverage
            + 0.20 * preferred_coverage
            + 0.10 * bm25_chunk_score
        ) * 100
        final_score = round(max(0.0, min(100.0, raw_score)), 2)

        # Step 8: risk flags
        risk_flags: list[RiskFlag] = []
        if self.config.risk_rules.get("keyword_gap"):
            flag = detect_keyword_gap(
                matched_required=len(matched_required),
                total_required=total_required,
                matched_preferred=len(matched_preferred),
                total_preferred=total_preferred,
                config=self.config,
            )
            if flag is not None:
                risk_flags.append(flag)

        # Step 9: evidence
        matched_evidence: list[MatchedEvidence] = [
            MatchedEvidence(
                category="skill",
                jd_term=k,
                resume_term=k,
                match_type="exact",
            )
            for k in matched_required + matched_preferred
        ]

        missing_evidence: list[MissingEvidence] = [
            MissingEvidence(category="required_skill", jd_term=k)
            for k in unmatched_required
        ] + [
            MissingEvidence(category="preferred_skill", jd_term=k)
            for k in unmatched_preferred
        ]

        return PlatformScore(
            platform=self.platform,
            final_score=final_score,
            layers={
                "keyword": LayerScore(
                    score=round(required_coverage, 4),
                    details={
                        "required_coverage": round(required_coverage, 4),
                        "preferred_coverage": round(preferred_coverage, 4),
                        "bm25_chunk_score": round(bm25_chunk_score, 4),
                        "matched_required": len(matched_required),
                        "total_required": total_required,
                        "matched_preferred": len(matched_preferred),
                        "total_preferred": total_preferred,
                    },
                )
            },
            risk_flags=risk_flags,
            matched_evidence=matched_evidence,
            missing_evidence=missing_evidence,
            config=self.config,
        )

    def _split_chunks(self, text: str) -> list[str]:
        return [line.strip() for line in text.splitlines() if len(line.strip()) >= 3]

    def _match_keywords(self, keywords: list[str], resume_text: str) -> tuple[list[str], list[str]]:
        resume_lower = resume_text.lower()
        matched = [k for k in keywords if k.lower() in resume_lower]
        unmatched = [k for k in keywords if k.lower() not in resume_lower]
        return matched, unmatched


from ats_score.platforms.registry import register  # noqa: E402

register(Platform.TALEO_LEGACY, TaleoScorer)
