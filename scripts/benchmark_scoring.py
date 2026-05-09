#!/usr/bin/env python
"""Benchmark ATS scoring pipeline — compare old subprocess vs new in-process paths.

Measures 6 scenarios, 5 runs each, reports median latency and speedup vs baseline.
"""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

# Ensure ats_score is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ats_score.schemas import JobDescription, Platform, Resume

# ---------------------------------------------------------------------------
# Fixed test data for reproducibility
# ---------------------------------------------------------------------------

RESUME_TEXT = (
    "Senior Python Developer\n"
    "8 years experience in Python, Django, AWS, PostgreSQL\n"
    "Skills: Python, Django, React, TypeScript, Docker, Kubernetes\n"
    "Work Experience:\n"
    "Software Engineer at Acme Corp — built REST APIs with Django and FastAPI\n"
    "DevOps Engineer at Beta Inc — managed AWS infrastructure with Terraform\n"
)

JD_TEXT = (
    "Backend Engineer\n"
    "Looking for a Backend Engineer with Python, AWS, Docker skills.\n"
    "Required: 5+ years Python, AWS or GCP, Docker, PostgreSQL.\n"
    "Preferred: Kubernetes, Terraform, GraphQL experience.\n"
)

RESUME = Resume(
    raw_text=RESUME_TEXT,
    job_titles=["Senior Python Developer", "Backend Engineer"],
    skills=["Python", "Django", "AWS", "PostgreSQL", "Docker", "Kubernetes"],
    source="benchmark",
)

JD = JobDescription(
    raw_text=JD_TEXT,
    job_title="Backend Engineer",
    required_skills=["Python", "AWS", "Docker", "PostgreSQL"],
    preferred_skills=["Kubernetes", "Terraform", "GraphQL"],
)

RESUME_ID = "00000000-0000-0000-0000-000000000001"
JOB_ID = "00000000-0000-0000-0000-000000000002"

N_RUNS = 5
ATSCORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def median_ms(timings: list[float]) -> float:
    return statistics.median(timings) * 1000


def speedup(baseline_ms: float, target_ms: float) -> str:
    if target_ms == 0:
        return "∞"
    ratio = baseline_ms / target_ms
    return f"{ratio:.1f}x"


# ---------------------------------------------------------------------------
# Scenario 1: OLD subprocess path
# ---------------------------------------------------------------------------

def bench_subprocess() -> list[float]:
    """Call batch_score.py via subprocess (old path)."""
    timings = []
    for _ in range(N_RUNS):
        # Write resume to temp file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", prefix="bench_resume_", delete=False
        ) as f:
            f.write(RESUME_TEXT)
            resume_path = f.name

        # Write JD to temp file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="bench_jd_", delete=False
        ) as f:
            json.dump({
                "job_title": JD.job_title,
                "jd_raw": JD.raw_text,
                "required_skills": JD.required_skills,
                "preferred_skills": JD.preferred_skills,
                "jd_hash": hashlib.sha256(JD.raw_text.encode()).hexdigest()[:16],
            }, f)
            jd_path = f.name

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "uv", "run", "python", "scripts/batch_score.py",
                "--resume-id", RESUME_ID,
                "--resume-text-file", resume_path,
                "--jd-text-file", jd_path,
                "--job-id", JOB_ID,
                "--platforms", "taleo_legacy,workday_semantic,greenhouse_scorecard",
                "--output", "json",
            ],
            cwd=ATSCORE_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        os.unlink(resume_path)
        os.unlink(jd_path)

        if proc.returncode != 0:
            print(f"  WARNING: subprocess failed: {proc.stderr[:200]}")

    return timings


# ---------------------------------------------------------------------------
# Scenario 2-4: NEW in-process paths
# ---------------------------------------------------------------------------

def bench_in_process_cold() -> list[float]:
    """First call — models loaded from disk, no cache."""
    timings = []
    for i in range(N_RUNS):
        # Fresh import to simulate cold start (first run only matters)
        if i > 0:
            from ats_score.scorer_pool import ScorerPool
            pool = ScorerPool()
            t0 = time.perf_counter()
            pool.score_all(RESUME, JD, use_cache=False)
            elapsed = time.perf_counter() - t0
        else:
            # Cold: import + model loading included in timing
            t0 = time.perf_counter()
            from ats_score.scorer_pool import ScorerPool
            pool = ScorerPool()
            pool.score_all(RESUME, JD, use_cache=False)
            elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


def bench_in_process_warm() -> list[float]:
    """Second call — models in memory, no pairwise cache yet."""
    from ats_score.scorer_pool import ScorerPool

    pool = ScorerPool()
    # Warm up: load models
    pool.score_all(RESUME, JD, use_cache=False)

    timings = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        pool.score_all(RESUME, JD, use_cache=False)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


def bench_cache_hit() -> list[float]:
    """Third+ call — pairwise features cached on disk."""
    from ats_score.scorer_pool import ScorerPool

    pool = ScorerPool()
    # First call: populate cache
    pool.score_all(RESUME, JD, use_cache=True)
    # Second call: cache should be warm (disk + memory)

    timings = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        pool.score_all(RESUME, JD, use_cache=True)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


# ---------------------------------------------------------------------------
# Scenario 5: One-platform vs all-platform
# ---------------------------------------------------------------------------

def bench_one_platform() -> list[float]:
    """Score only Taleo (single platform)."""
    from ats_score.scorer_pool import ScorerPool

    pool = ScorerPool()
    # Warm up
    pool.score_one(RESUME, JD, Platform.TALEO_LEGACY)

    timings = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        pool.score_one(RESUME, JD, Platform.TALEO_LEGACY)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


def bench_all_platforms_warm() -> list[float]:
    """Score all 3 platforms (warm, for fair comparison)."""
    from ats_score.scorer_pool import ScorerPool

    pool = ScorerPool()
    pool.score_all(RESUME, JD)  # warm

    timings = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        pool.score_all(RESUME, JD)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


# ---------------------------------------------------------------------------
# Scenario 6: Quick scorer vs full scorer
# ---------------------------------------------------------------------------

def bench_quick_scorer() -> list[float]:
    """Keyword-only QuickScorer (no ML)."""
    from ats_score.scorer_pool import ScorerPool

    pool = ScorerPool()
    pool.score_quick(RESUME, JD)  # warm

    timings = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        pool.score_quick(RESUME, JD)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
    return timings


def bench_full_scorer_warm() -> list[float]:
    """Full multi-platform (warm, for fair comparison)."""
    # Same as bench_all_platforms_warm — reuse for table clarity
    return bench_all_platforms_warm()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 78)
    print("ATS Scoring Benchmark")
    print(f"  {N_RUNS} runs per scenario, reporting median")
    print("=" * 78)

    scenarios = [
        ("1. OLD subprocess",            bench_subprocess),
        ("2. NEW in-process cold",        bench_in_process_cold),
        ("3. NEW in-process warm",        bench_in_process_warm),
        ("4. Cache-hit repeated",         bench_cache_hit),
        ("5a. One-platform (Taleo)",      bench_one_platform),
        ("5b. All-platform (3 platforms)", bench_all_platforms_warm),
        ("6a. Quick scorer (keyword-only)", bench_quick_scorer),
        ("6b. Full scorer (3 platforms)",  bench_full_scorer_warm),
    ]

    results: list[tuple[str, float]] = []

    for name, bench_fn in scenarios:
        print(f"\n  Running: {name} ...", end=" ", flush=True)
        timings = bench_fn()
        med = median_ms(timings)
        results.append((name, med))
        print(f"median={med:.0f} ms  (raw: {[f'{t*1000:.0f}' for t in timings]})")

    # Table
    baseline_ms = results[0][1] if results else 1.0
    print(f"\n{'=' * 78}")
    print(f"{'Scenario':40s} {'Median (ms)':>12s} {'Speedup':>10s}")
    print("-" * 78)
    for name, med in results:
        sp = speedup(baseline_ms, med) if med > 0 else "∞"
        print(f"{name:40s} {med:>10.0f} ms {sp:>10s}")

    print("-" * 78)
    print(f"Baseline: old subprocess = {baseline_ms:.0f} ms")
    print("=" * 78)


if __name__ == "__main__":
    main()
