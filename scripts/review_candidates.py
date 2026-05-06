#!/usr/bin/env python
"""List candidates with status='approved_pending_review' for human review."""
from __future__ import annotations

import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    resp = (supabase.table("skill_candidates").select("*")
            .eq("status", "approved_pending_review")
            .execute())
    for c in resp.data:
        print(f"  {c['skill_id']:30s}  {c.get('preferred_label', '')}")
    print(f"\n{len(resp.data)} candidates pending review.")


if __name__ == "__main__":
    main()
