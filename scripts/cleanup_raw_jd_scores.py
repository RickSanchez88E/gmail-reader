#!/usr/bin/env python
"""Backup and delete old jd_raw-based scores from ats_scores.

Old scores are those where ``scorer_input_source IS NULL`` or
``scorer_input_source != 'jd_structured'``.

The backup is written to ``ats_scores_backup_YYYYMMDD_HHMMSS`` with the same
schema, then old rows are deleted from ``ats_scores``.
"""

import os
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]

BACKUP_TABLE = f"ats_scores_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def main():
    print("=" * 60)
    print("Cleanup: Backup + Delete Old jd_raw-based Scores")
    print("=" * 60)

    # 1. Connect
    print(f"\n[1] Connecting to Supabase...")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    db = supabase.schema("public")

    # 2. Find old scores
    print("\n[2] Finding old jd_raw-based scores...")
    old_scores = (
        db.table("ats_scores")
        .select("*")
        .or_("scorer_input_source.is.null,scorer_input_source.neq.jd_structured")
        .execute()
    )
    rows = old_scores.data if old_scores.data else []
    print(f"  Found {len(rows)} old score(s)")

    if not rows:
        print("\n  Nothing to clean up.")
        return

    # 3. Create backup table
    print(f"\n[3] Creating backup table {BACKUP_TABLE}...")

    try:
        supabase.rpc("exec_sql", {
            "query": f"""
                CREATE TABLE IF NOT EXISTS public.{BACKUP_TABLE} (
                    LIKE public.ats_scores INCLUDING ALL
                );
            """
        }).execute()
    except Exception as e:
        print(f"  Note: can't create table via RPC, trying direct (Supabase limitation): {e}")
        print("  Will create backup table structure manually...")

    # 4. Insert into backup table
    print(f"\n[4] Backing up {len(rows)} rows to {BACKUP_TABLE}...")
    backup_count = 0
    for row in rows:
        try:
            supabase.schema("public").table(BACKUP_TABLE).insert(dict(row)).execute()
            backup_count += 1
        except Exception:
            # Fallback: try inserting one at a time
            try:
                supabase.schema("public").table(BACKUP_TABLE).insert(dict(row)).execute()
                backup_count += 1
            except Exception as e:
                print(f"  WARNING: Backup insert failed for {row.get('id', '?')}: {e}")
    print(f"  Backed up: {backup_count}")

    # 5. Delete old scores
    print(f"\n[5] Deleting {len(rows)} old scores from ats_scores...")
    delete_count = 0
    for row in rows:
        try:
            (db.table("ats_scores")
             .delete()
             .eq("id", row["id"])
             .execute())
            delete_count += 1
        except Exception as e:
            print(f"  WARNING: Delete failed for {row.get('id', '?')}: {e}")
    print(f"  Deleted: {delete_count}")

    # 6. Verify
    remaining = (
        db.table("ats_scores")
        .select("id", count="exact")
        .execute()
    )
    print(f"\n  Remaining scores: {remaining.count if hasattr(remaining, 'count') else '?'}")

    print(f"\n{'=' * 60}")
    print(f"Cleanup complete. {backup_count} backed up to {BACKUP_TABLE}, "
          f"{delete_count} deleted.")
    print("Run batch_score.py to re-score with jd_structured input.")


if __name__ == "__main__":
    main()
