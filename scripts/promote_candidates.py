#!/usr/bin/env python
"""Scan skill_candidates where distinct_jd_count >= threshold, print review queue."""
from __future__ import annotations

import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

THRESHOLD = int(os.environ.get("PROMOTION_THRESHOLD", "3"))


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    resp = (supabase.table("skill_candidates").select("*")
            .eq("status", "candidate")
            .gte("distinct_jd_count", THRESHOLD)
            .execute())
    for c in resp.data:
        print(f"  {c['normalized_form']:30s}  jd_count={c['distinct_jd_count']:3d}  "
              f"company_count={c['distinct_company_count']:3d}")
    print(f"\n{len(resp.data)} candidates ready for review. Run review_candidates.py next.")


if __name__ == "__main__":
    main()
