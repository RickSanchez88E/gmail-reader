#!/usr/bin/env python
"""Batch score all jobs with descriptions against the CV."""

import dataclasses
import hashlib
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

from ats_score.extract import extract_text
from ats_score.jd_parse import jd_structured_to_job_description
from ats_score.platforms import get_platform_scorer, list_platforms
from ats_score.platforms.base import compute_config_hash
from ats_score.schemas import Resume
from ats_score.storage import AtsStorage, ResumeRecord, ScoreRecord

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
JD_PARSE_SCHEMA = os.environ.get("JD_PARSE_SCHEMA", "jobs")
JD_PARSE_TABLE = os.environ.get("JD_PARSE_TABLE", "jd_structured")
CV_PATH = "cv/master cv-optimise_origin.pdf"


def main():
    print("=" * 60)
    print("ATS Market Simulator — Batch Score")
    print("=" * 60)

    # 1. Extract CV
    print(f"\n[1] Loading CV from: {CV_PATH}")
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
        source="cv/batch-score",
    )
    resume_hash = hashlib.sha256(raw_text.encode()).hexdigest()[:16]
    print(f"  text: {len(raw_text)} chars, hash: {resume_hash}")

    # 2. Connect
    print("\n[2] Connecting to Supabase...")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    storage = AtsStorage(supabase, schema="public")

    # 3. Upsert resume
    resume_rec = ResumeRecord(
        id=uuid4(),
        resume_hash=resume_hash,
        raw_text=raw_text,
        parsed_json={"job_titles": resume.job_titles, "skills": resume.skills},
        job_titles=resume.job_titles,
        skills=resume.skills,
        source_format="pdf",
        label="master cv-optimise_origin",
        created_at=datetime.now(timezone.utc),
    )
    stored = storage.upsert_resume(resume_rec)
    print(f"  resume_id: {stored.id}")
    resume_id = stored.id

    # 4. Fetch structured JDs with status=ok
    print("\n[3] Fetching structured JDs (status=ok)...")
    jd_resp = (
        supabase.schema(JD_PARSE_SCHEMA)
        .table(JD_PARSE_TABLE)
        .select("id, job_id, job_title, required_skills, preferred_skills, jd_raw, jd_hash, status")
        .eq("status", "ok")
        .order("created_at")
        .execute()
    )
    structured_rows = jd_resp.data if jd_resp.data else []
    print(f"  got {len(structured_rows)} parsed JDs from {JD_PARSE_SCHEMA}.{JD_PARSE_TABLE}")

    if not structured_rows:
        print("  No parsed JDs found! Run scripts/parse_jd_structured.py first.")
        sys.exit(1)

    # 5. Score all jobs
    print(f"\n[4] Scoring {len(structured_rows)} jobs × {len(list_platforms())} platforms...")
    t_start = time.time()
    platforms = list_platforms()
    scorers = {p: get_platform_scorer(p) for p in platforms}
    results: dict[str, list[float]] = {p.value: [] for p in platforms}
    risk_counts: dict[str, Counter] = {p.value: Counter() for p in platforms}
    scores_written = 0
    errors = 0

    for idx, row in enumerate(structured_rows, 1):
        jd_structured_id = row["id"]
        job_id = row["job_id"]

        # Build JDStructured from row data
        from ats_score.jd_parse import JDStructured

        parsed = JDStructured(
            id=row["id"],
            job_id=row["job_id"],
            job_title=row.get("job_title", ""),
            required_skills=row.get("required_skills") or [],
            preferred_skills=row.get("preferred_skills") or [],
            jd_raw=row.get("jd_raw", ""),
            jd_hash=row.get("jd_hash", ""),
            status=row.get("status", "ok"),
        )
        jd = jd_structured_to_job_description(parsed)
        job_title = jd.job_title
        job_short = job_title[:30] if job_title else str(job_id)[:8]

        for platform in platforms:
            try:
                result = scorers[platform].score(resume, jd)
                config_hash = compute_config_hash(result.config)

                score_rec = ScoreRecord(
                    id=uuid4(),
                    job_id=job_id,
                    resume_id=resume_id,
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
                    jd_structured_id=jd_structured_id,
                    scorer_input_source="jd_structured",
                    created_at=datetime.now(timezone.utc),
                )

                storage.upsert_score_result(score_rec)
                scores_written += 1

                results[platform.value].append(result.final_score)
                for rf in result.risk_flags:
                    risk_counts[platform.value][rf.code] += 1

            except Exception as e:
                errors += 1
                print(f"  ERROR [{idx}/{len(structured_rows)}] {platform.value}: {job_short} → {e}")

        if idx % 50 == 0:
            elapsed = time.time() - t_start
            rate = idx / elapsed
            print(f"  [{idx}/{len(structured_rows)}] {int(elapsed)}s, {rate:.1f} jobs/s, "
                  f"{scores_written} scores, {errors} errors")

    elapsed = time.time() - t_start
    print(f"\n  Done in {elapsed:.0f}s. {scores_written} scores, {errors} errors")

    # 6. Score distribution report
    print(f"\n{'=' * 60}")
    print("Score Distribution Report")
    print(f"{'=' * 60}")
    print(f"{'Platform':25s} {'Count':>6s} {'Min':>6s} {'Max':>6s} {'Mean':>6s} "
          f"{'P50':>6s} {'P75':>6s} {'P90':>6s} {'Std':>6s}")
    print("-" * 75)

    all_by_plat: dict[str, list[float]] = {}
    for platform in platforms:
        scores = results[platform.value]
        all_by_plat[platform.value] = scores
        if not scores:
            print(f"{platform.value:25s} {'0':>6s} {'N/A':>6s}")
            continue

        mn = min(scores)
        mx = max(scores)
        mean = statistics.mean(scores)
        p50 = statistics.median(scores)
        sorted_s = sorted(scores)
        p75 = sorted_s[int(len(sorted_s) * 0.75)]
        p90 = sorted_s[int(len(sorted_s) * 0.90)]
        std = statistics.stdev(scores) if len(scores) > 1 else 0.0

        print(f"{platform.value:25s} {len(scores):>6d} {mn:>6.1f} {mx:>6.1f} "
              f"{mean:>6.1f} {p50:>6.1f} {p75:>6.1f} {p90:>6.1f} {std:>6.1f}")

    # 7. Cross-platform correlation matrix
    print(f"\n{'=' * 60}")
    print("Cross-Platform Pearson Correlation")
    print(f"{'=' * 60}")
    pv_list = [p.value for p in platforms]
    # Line up scores by job index (assumes same ordering across platforms)
    print(f"{'':25s}", end="")
    for p2 in pv_list:
        print(f"{p2:>20s}", end="")
    print()
    print("-" * (25 + 20 * len(pv_list)))
    for p1 in pv_list:
        print(f"{p1:25s}", end="")
        for p2 in pv_list:
            s1 = all_by_plat[p1]
            s2 = all_by_plat[p2]
            if len(s1) != len(s2):
                r = "N/A"
            elif len(s1) < 2:
                r = "N/A"
            else:
                try:
                    corr = statistics.correlation(s1, s2)
                    r = f"{corr:>+19.4f}"
                except statistics.StatisticsError:
                    r = "N/A"
            print(r, end="")
        print()

    # 8. Risk flag summary
    print(f"\n{'=' * 60}")
    print("Risk Flag Summary (total occurrences)")
    print(f"{'=' * 60}")
    for platform in platforms:
        pv = platform.value
        rc = risk_counts.get(pv, Counter())
        if rc:
            print(f"\n  {pv}:")
            for code, cnt in rc.most_common():
                print(f"    {code}: {cnt}")

    # 8. Correlation: top/bottom jobs across platforms
    print(f"\n{'=' * 60}")
    print("Cross-Platform Comparison (Top 5 jobs per platform)")
    print(f"{'=' * 60}")

    # Find jobs scored by all platforms
    job_scores: dict[str, dict[str, Any]] = {}
    for row in structured_rows:
        jid_str = str(row["job_id"])
        job_title = row.get("job_title") or "Untitled"
        job_scores[jid_str] = {"_title": job_title}

    # Re-query the latest scores for this resume
    stored_scores = storage.get_latest_scores_for_resume(resume_id)
    for ss in stored_scores:
        jid_str = str(ss.job_id)
        if jid_str not in job_scores:
            job_scores[jid_str] = {"_title": "unknown"}
        job_scores[jid_str][ss.platform] = ss.final_score

    for platform in platforms:
        pv = platform.value
        ranked = sorted(
            [(js.get(pv, -1), jid, js.get("_title", "")) for jid, js in job_scores.items()
             if pv in js and js[pv] >= 0],
            reverse=True,
        )[:5]

        print(f"\n  Top 5 — {pv}:")
        for score, jid, title in ranked:
            t = title[:40] if title else jid[:8]
            print(f"    {score:6.2f} | {t}")

    print(f"\n{'=' * 60}")
    print("Batch score complete!")


if __name__ == "__main__":
    main()
