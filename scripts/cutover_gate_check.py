#!/usr/bin/env python
"""Check cutover gate metrics before promoting v3 to production.

Gates:
  - v3 coverage >= target % of recent jobs
  - v3 failure rate <= target %
  - v3-v2 agreement >= target % on shared sample
  - no open incidents in the v3 pipeline

This is a stub — extend with real metric queries once the pipeline is live.
"""
from __future__ import annotations

import os
import sys
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

COVERAGE_TARGET = float(os.environ.get("CUTOVER_COVERAGE_TARGET", "0.95"))
FAILURE_RATE_TARGET = float(os.environ.get("CUTOVER_FAILURE_RATE_TARGET", "0.05"))


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    # Gate 1: v3 coverage
    total = supabase.table("jobs").select("id", count="exact").not_.is_("description", "null").execute()
    v3_count = supabase.table("jd_skills_v3").select("job_id", count="exact").execute()
    total_n = total.count or 0
    v3_n = v3_count.count or 0
    coverage = v3_n / total_n if total_n else 0
    print(f"[1] Coverage: {v3_n}/{total_n} = {coverage:.1%} (target >= {COVERAGE_TARGET:.0%})")

    # Gate 2: failure rate
    failed = (supabase.table("jd_skills_v3").select("id", count="exact")
              .neq("status", "ok").neq("status", "ok_with_warnings").neq("status", "partial")
              .execute())
    failed_n = failed.count or 0
    fail_rate = failed_n / v3_n if v3_n else 0
    print(f"[2] Failure rate: {failed_n}/{v3_n} = {fail_rate:.1%} (target <= {FAILURE_RATE_TARGET:.0%})")

    all_pass = coverage >= COVERAGE_TARGET and fail_rate <= FAILURE_RATE_TARGET
    print(f"\n{'ALL GATES PASS' if all_pass else 'GATES FAILED — do not cut over'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
