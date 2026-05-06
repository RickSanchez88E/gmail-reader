#!/usr/bin/env python
"""Generate a weekly health report for the v3 JD parse pipeline.

Reports:
  - total jobs parsed this week
  - status distribution
  - average skills per job
  - top 20 most-selected skills
  - new candidates created

This is a stub — extend with real metric queries once the pipeline is live.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

    # Jobs parsed this week
    weekly = (supabase.table("jd_skills_v3").select("*")
              .gte("created_at", week_ago).execute())
    print(f"Jobs parsed this week: {len(weekly.data)}")

    # Status distribution
    from collections import Counter
    statuses = Counter(r["status"] for r in weekly.data)
    for s, n in statuses.most_common():
        print(f"  {s}: {n}")

    # Average skills per job
    skill_counts = [len(r.get("required_skill_ids", [])) for r in weekly.data]
    if skill_counts:
        avg = sum(skill_counts) / len(skill_counts)
        print(f"\nAverage required skills per job: {avg:.1f}")

    print("\n(extended metrics not yet implemented)")


if __name__ == "__main__":
    main()
