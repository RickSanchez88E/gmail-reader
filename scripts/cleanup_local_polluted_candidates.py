#!/usr/bin/env python
"""Identify and (optionally) reject polluted skill_candidate rows.

These rows were inserted by the v1.2.6 pre-violation rerouting bug. They have
fake skill_id-style surface_forms like 'local:react: React' or 'local:ai',
zero observation counts, and pollute the governance/review queue.

Default mode is DRY-RUN — only prints scope and sample rows. Pass
``--apply --confirm`` to actually update status to 'rejected' (the only
allowed terminal status for an unwanted candidate). Audit metadata is
merged into ``llm_self_judge``. Rows are NEVER deleted.

Allowed candidate statuses (per DB check constraint):
  candidate, approved_pending_review, approved, alias_of, rejected

Filter (matches user-spec SQL):
  status = 'candidate'
  AND evidence_count = 0
  AND distinct_jd_count = 0
  AND distinct_company_count = 0
  AND (
       normalized_form LIKE 'local:%'
    OR normalized_form LIKE '%:%:%'
    OR EXISTS (SELECT 1 FROM unnest(surface_forms) sf
               WHERE sf LIKE 'local:%' OR sf LIKE '%:%:%')
  )

Safety: aborts if any matching candidate has rows in
``skill_candidate_observations``, unless --force is given.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]


CLEANUP_REASON = (
    "fake local:* or skill_id-style surface_form inserted by v1.2.6 reroute bug"
)
CLEANUP_SCRIPT = "cleanup_local_polluted_candidates.py"
CLEANUP_ACTION = "rejected_polluted_local_candidate"


def _is_polluted(row: dict) -> bool:
    nf = row.get("normalized_form") or ""
    if nf.startswith("local:"):
        return True
    if nf.count(":") >= 2:
        return True
    for sf in row.get("surface_forms") or []:
        if not isinstance(sf, str):
            continue
        if sf.startswith("local:") or sf.count(":") >= 2:
            return True
    return False


def build_cleanup_judge(existing: dict | None, *, now_iso: str,
                        previous_status: str) -> dict:
    """Merge audit metadata into the existing llm_self_judge dict.

    We never overwrite unrelated keys; we only stamp the cleanup fields.
    """
    payload = dict(existing or {})
    payload.update({
        "cleanup_action": CLEANUP_ACTION,
        "cleanup_reason": CLEANUP_REASON,
        "cleanup_script": CLEANUP_SCRIPT,
        "cleaned_at": now_iso,
        "previous_status": previous_status,
    })
    return payload


def count_observations(db, candidate_ids: list[str]) -> int:
    """Return number of observation rows referencing any of these candidates."""
    if not candidate_ids:
        return 0
    try:
        resp = (
            db.table("skill_candidate_observations")
            .select("candidate_id", count="exact")
            .in_("candidate_id", candidate_ids)
            .execute()
        )
    except Exception as e:
        # Surface to caller — do NOT silently treat as zero.
        raise RuntimeError(f"observation pre-check failed: {e}") from e
    if getattr(resp, "count", None) is not None:
        return int(resp.count)
    return len(resp.data or [])


def apply_cleanup(db, polluted: list[dict], *, force: bool) -> dict:
    """Reject polluted candidates and stamp audit metadata.

    Returns a dict: {updated, aborted, reason, failures}.
    Fails loud — collects per-row failures so the caller can report them.
    """
    candidate_ids = [r["candidate_id"] for r in polluted]
    obs_count = count_observations(db, candidate_ids)
    if obs_count > 0 and not force:
        return {
            "updated": 0, "aborted": True, "failures": [],
            "reason": (f"{obs_count} observation row(s) reference these "
                       f"candidates; refusing to reject. Use --force to override."),
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    failures: list[tuple[str, str]] = []
    updated = 0
    for row in polluted:
        new_judge = build_cleanup_judge(
            row.get("llm_self_judge") or {},
            now_iso=now_iso,
            previous_status=row.get("status", "candidate"),
        )
        try:
            (db.table("skill_candidates")
                .update({"status": "rejected", "llm_self_judge": new_judge})
                .eq("candidate_id", row["candidate_id"])
                .execute())
            updated += 1
        except Exception as e:
            failures.append((row["candidate_id"], str(e)))
    return {"updated": updated, "aborted": False, "reason": "",
            "failures": failures}


def fetch_polluted(db) -> list[dict]:
    resp = (
        db.table("skill_candidates")
        .select("candidate_id, normalized_form, surface_forms, "
                "evidence_count, distinct_jd_count, distinct_company_count, "
                "first_seen_at, last_seen_at, status, llm_self_judge")
        .eq("status", "candidate")
        .eq("evidence_count", 0)
        .eq("distinct_jd_count", 0)
        .eq("distinct_company_count", 0)
        .execute()
    )
    return [r for r in (resp.data or []) if _is_polluted(r)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="Actually reject. Without this flag, dry-run only.")
    parser.add_argument("--confirm", action="store_true",
                        help="Required with --apply for safety.")
    parser.add_argument("--force", action="store_true",
                        help="Override the observation-exists abort. Use with care.")
    parser.add_argument("--limit", type=int, default=20,
                        help="Sample rows to print in dry-run (default 20).")
    args = parser.parse_args()

    print("=" * 60)
    print("Cleanup: polluted skill_candidates (local:* / fake skill_ids)")
    print("=" * 60)

    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    db = supabase.schema("jobs")

    print("\n[1] Fetching candidates with status='candidate' and zero counts...")
    polluted = fetch_polluted(db)
    print(f"    polluted rows: {len(polluted)}")

    if polluted:
        first_seen = min((r.get("first_seen_at") or "") for r in polluted)
        last_seen = max((r.get("last_seen_at") or "") for r in polluted)
        print(f"    first_seen: {first_seen}")
        print(f"    last_seen:  {last_seen}")

    obs_count = count_observations(db, [r["candidate_id"] for r in polluted])
    print(f"\n[2] observation rows referencing these candidates: {obs_count}")
    if obs_count > 0:
        print("    NOTE: nonzero observation_refs — safe-mode will abort"
              " unless --force is set.")

    print(f"\n[3] Sample (up to {args.limit}):")
    for r in sorted(polluted, key=lambda x: x.get("last_seen_at") or "",
                    reverse=True)[: args.limit]:
        print(f"  - {r['candidate_id'][:8]}  "
              f"nf={r.get('normalized_form')!r:<40}  "
              f"sf={r.get('surface_forms')}")

    if not args.apply:
        print("\n[DRY-RUN] No changes made. Re-run with --apply --confirm to reject.")
        return 0

    if not args.confirm:
        print("\n[ERROR] --apply requires --confirm. Aborting.", file=sys.stderr)
        return 2

    print(f"\n[4] Rejecting {len(polluted)} rows (status='rejected')...")
    result = apply_cleanup(db, polluted, force=args.force)
    if result["aborted"]:
        print(f"    ABORTED: {result['reason']}", file=sys.stderr)
        return 3
    print(f"    updated_count: {result['updated']}/{len(polluted)}")
    if result["failures"]:
        print(f"    FAILURES ({len(result['failures'])}):", file=sys.stderr)
        for cid, err in result["failures"]:
            print(f"      {cid}: {err}", file=sys.stderr)
        return 4

    # Post-apply verification
    remaining = fetch_polluted(db)
    print(f"\n[5] Post-verify: remaining active polluted rows = {len(remaining)} (expect 0)")
    return 0 if remaining == [] else 5


if __name__ == "__main__":
    sys.exit(main())
