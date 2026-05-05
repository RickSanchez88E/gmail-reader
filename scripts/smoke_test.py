#!/usr/bin/env python
"""E2E smoke test: read CV → score vs 10 JD → write to Supabase → verify."""

import dataclasses
import hashlib
import os
import sys
from datetime import datetime
from uuid import UUID, uuid4

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

from ats_score.extract import extract_text
from ats_score.platforms import get_platform_scorer, list_platforms
from ats_score.platforms.base import compute_config_hash
from ats_score.schemas import JobDescription, Platform, Resume
from ats_score.storage import AtsStorage, ResumeRecord, ScoreRecord

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]

CV_PATH = "cv/master cv-optimise_origin.pdf"
JOB_LIMIT = 10


def main():
    print("=" * 60)
    print("ATS Market Simulator — E2E Smoke Test")
    print("=" * 60)

    # 1. Extract CV
    print(f"\n[1] Extracting CV from: {CV_PATH}")
    raw_text = extract_text(CV_PATH)
    resume = Resume(
        raw_text=raw_text,
        job_titles=["Network & Security Engineer", "Security Operations Analyst"],
        skills=[
            "Cisco IOS", "FortiGate", "VLAN", "ACL", "SASE",
            "ESET EDR", "Nessus", "Tenable", "Active Directory",
            "DNS", "DHCP", "SIEM", "WAF", "ISO 27001", "IAM",
            "TLS", "DNS", "Cloudflare", "vulnerability remediation",
            "phishing simulation", "firewall",
        ],
        source="cv/smoke-test",
    )
    resume_hash = hashlib.sha256(raw_text.encode()).hexdigest()[:16]
    print(f"  text length: {len(raw_text)} chars")
    print(f"  resume_hash: {resume_hash}")

    # 2. Connect to Supabase
    print(f"\n[2] Connecting to Supabase...")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    storage = AtsStorage(supabase, schema="public")

    # Verify connection
    try:
        resp = supabase.table("ats_resumes").select("*").limit(1).execute()
        print(f"  connected. ats_resumes rows: {len(resp.data)}")
    except Exception as e:
        print(f"  ERROR: {e}")
        sys.exit(1)

    # 3. Upsert resume
    print(f"\n[3] Upserting resume...")
    resume_rec = ResumeRecord(
        id=uuid4(),
        resume_hash=resume_hash,
        raw_text=raw_text,
        parsed_json={"job_titles": resume.job_titles, "skills": resume.skills},
        job_titles=resume.job_titles,
        skills=resume.skills,
        source_format="pdf",
        label="master cv-optimise_origin",
        created_at=datetime.now(),
    )
    stored_resume = storage.upsert_resume(resume_rec)
    print(f"  resume_id: {stored_resume.id}")

    # 4. Fetch 10 jobs from DB
    print(f"\n[4] Fetching {JOB_LIMIT} jobs from jobs.jobs...")
    jobs_resp = (
        supabase.schema("jobs").table("jobs")
        .select("id, job_title, job_description")
        .not_.is_("job_description", "null")
        .limit(JOB_LIMIT)
        .execute()
    )
    jobs = jobs_resp.data
    if not jobs:
        print("  No jobs found! Check Supabase data.")
        sys.exit(1)
    print(f"  got {len(jobs)} jobs")

    # 5. Score each job with all 3 platforms
    print(f"\n[5] Scoring {len(jobs)} jobs × {len(list_platforms())} platforms...")
    platforms = list_platforms()
    scores_written = 0

    for job in jobs:
        job_id = UUID(job["id"])
        job_title = job.get("job_title") or ""
        job_desc = job.get("job_description") or ""

        if not job_desc.strip():
            print(f"  skipping job {job_id}: empty description")
            continue

        jd = JobDescription(raw_text=job_desc, job_title=job_title)

        for platform in platforms:
            try:
                scorer = get_platform_scorer(platform)
                result = scorer.score(resume, jd)

                config_hash = compute_config_hash(result.config)

                score_rec = ScoreRecord(
                    id=uuid4(),
                    job_id=job_id,
                    resume_id=stored_resume.id,
                    platform=platform.value,
                    final_score=result.final_score,
                    layer_scores={
                        k: {"score": v.score, "details": v.details}
                        for k, v in result.layers.items()
                    },
                    risk_flags=[f.model_dump() for f in result.risk_flags],
                    matched_evidence=[e.model_dump() for e in result.matched_evidence],
                    missing_evidence=[e.model_dump() for e in result.missing_evidence],
                    scorer_version=result.config.scorer_version,
                    model_versions=result.config.model_versions,
                    config=dataclasses.asdict(result.config),
                    config_hash=config_hash,
                    created_at=datetime.now(),
                )

                storage.upsert_score_result(score_rec)
                scores_written += 1

                print(f"  {platform.value:25s} | {job_id!s:.8s}... | {result.final_score:6.2f} | "
                      f"flags={len(result.risk_flags):2d} | matched={len(result.matched_evidence):2d} | "
                      f"missing={len(result.missing_evidence):2d}")

            except Exception as e:
                print(f"  {platform.value:25s} | {job_id!s:.8s}... | ERROR: {e}")

    # 6. Verify: query back the scores
    print(f"\n[6] Verification — query latest scores for resume...")
    stored_scores = storage.get_latest_scores_for_resume(stored_resume.id)
    print(f"  found {len(stored_scores)} score records")

    # Group by platform
    from collections import Counter
    platform_counts = Counter(s.platform for s in stored_scores)
    for p, cnt in platform_counts.most_common():
        platform_scores = [s for s in stored_scores if s.platform == p]
        avg = sum(s.final_score for s in platform_scores) / len(platform_scores)
        print(f"  {p:25s}: {cnt:3d} scores, avg={avg:.2f}")

    # 7. Verify idempotency
    print(f"\n[7] Idempotency check — re-insert same scores...")
    # Pick the first score record and try to insert again (same UNIQUE key)
    if stored_scores:
        first = stored_scores[0]
        dup = ScoreRecord(
            id=uuid4(),
            job_id=first.job_id,
            resume_id=first.resume_id,
            platform=first.platform,
            final_score=first.final_score,
            layer_scores=first.layer_scores,
            risk_flags=first.risk_flags,
            matched_evidence=first.matched_evidence,
            missing_evidence=first.missing_evidence,
            scorer_version=first.scorer_version,
            model_versions=first.model_versions,
            config=first.config,
            config_hash=first.config_hash,
            created_at=datetime.now(),
        )
        dup_result = storage.upsert_score_result(dup)
        recheck = storage.get_latest_scores_for_resume(stored_resume.id)
        if len(recheck) == len(stored_scores):
            print(f"  PASS: duplicate insert returned {len(recheck)} rows (same as before)")
        else:
            print(f"  FAIL: expected {len(stored_scores)} rows, got {len(recheck)}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Smoke test complete!")
    print(f"  Jobs scored: {len(jobs)}")
    print(f"  Scores written: {scores_written}")
    print(f"  Resume ID: {stored_resume.id}")
    print(f"  Score records in DB: {len(stored_scores)}")


if __name__ == "__main__":
    main()
