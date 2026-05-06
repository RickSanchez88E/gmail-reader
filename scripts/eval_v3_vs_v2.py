#!/usr/bin/env python
"""Compare v3 taxonomy-anchored output against v2 jd_parse output on a sample of JDs.

This is a stub — extend with real diff logic once both pipelines are stable.
"""
from __future__ import annotations

import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SAMPLE_SIZE = int(os.environ.get("EVAL_SAMPLE_SIZE", "20"))


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    # Fetch a sample of jobs that have both v3 and v2 results
    v3 = supabase.table("jd_skills_v3").select("job_id").limit(SAMPLE_SIZE).execute()
    v3_ids = {r["job_id"] for r in v3.data}
    if not v3_ids:
        print("No v3 results found. Run parse_jd_v3.py first.")
        return

    v2 = (supabase.table("jd_structured").select("job_id")
          .in_("job_id", list(v3_ids)).execute())
    v2_ids = {r["job_id"] for r in v2.data}
    common = v3_ids & v2_ids
    print(f"Jobs with both v2 and v3: {len(common)}/{len(v3_ids)}")

    # Stub: add detailed diff logic here
    for job_id in sorted(common)[:5]:
        print(f"\n--- job_id={job_id} ---")
        print("  (diff logic not yet implemented)")


if __name__ == "__main__":
    main()
