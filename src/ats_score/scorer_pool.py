"""ScorerPool — orchestrates shared feature extraction + parallel platform scoring.

Computes PairwiseFeatures once, then scores all requested platforms concurrently.
Also provides a quick scoring path that bypasses ML entirely.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

from ats_score.pairwise_features import FullFeatureExtractor, PairwiseFeatureCache
from ats_score.platforms import get_platform_scorer
from ats_score.quick_scorer import QuickScorer
from ats_score.schemas import JobDescription, Platform, PlatformScore, Resume


class ScorerPool:
    """Orchestrates feature extraction and parallel platform scoring.

    Features are computed once and shared across all platform scorers.
    """

    def __init__(self, cache_dir: str | None = None):
        self._full_extractor = FullFeatureExtractor()
        self._pairwise_cache = PairwiseFeatureCache(cache_dir=cache_dir)
        self._quick_scorer = QuickScorer(cache_dir=cache_dir)

    def score_all(
        self,
        resume: Resume,
        jd: JobDescription,
        platforms: list[Platform] | None = None,
        use_cache: bool = True,
        timeout_seconds: int = 30,
    ) -> list[PlatformScore]:
        """Score resume against JD on all requested platforms in parallel.

        Features are extracted once and shared across all scorers.
        ThreadPool timeout is a wait timeout — threads continue running
        after timeout expires.
        """
        if platforms is None:
            platforms = [
                Platform.TALEO_LEGACY,
                Platform.WORKDAY_SEMANTIC,
                Platform.GREENHOUSE_SCORECARD,
            ]

        # Extract pairwise features once
        if use_cache:
            features = self._pairwise_cache.get_or_compute(resume, jd, self._full_extractor)
        else:
            features = self._full_extractor.extract(resume, jd)

        # Score all platforms in parallel
        def _score_one(platform: Platform) -> PlatformScore:
            scorer = get_platform_scorer(platform)
            return scorer.score(resume, jd, features=features)

        results: list[PlatformScore] = []
        with ThreadPoolExecutor(max_workers=len(platforms)) as executor:
            futures = {executor.submit(_score_one, p): p for p in platforms}
            try:
                for future in as_completed(futures, timeout=timeout_seconds):
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception:
                        platform = futures[future]
                        # Return a zero-score result on error so caller doesn't crash
                        results.append(
                            PlatformScore(
                                platform=platform,
                                final_score=0.0,
                                layers={},
                                risk_flags=[],
                                matched_evidence=[],
                                missing_evidence=[],
                                config=get_platform_scorer(platform).config,
                            )
                        )
            except TimeoutError:
                pass  # Return whatever results we have

        return results

    def score_one(
        self,
        resume: Resume,
        jd: JobDescription,
        platform: Platform,
        use_cache: bool = True,
    ) -> PlatformScore:
        """Score a single platform using shared features."""
        if use_cache:
            features = self._pairwise_cache.get_or_compute(resume, jd, self._full_extractor)
        else:
            features = self._full_extractor.extract(resume, jd)

        scorer = get_platform_scorer(platform)
        return scorer.score(resume, jd, features=features)

    def score_quick(
        self,
        resume: Resume,
        jd: JobDescription,
        use_cache: bool = True,
    ) -> PlatformScore:
        """Score using QuickScorer only (keyword overlap, zero ML)."""
        return self._quick_scorer.score(resume, jd, use_cache=use_cache)
