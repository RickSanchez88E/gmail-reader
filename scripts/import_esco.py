#!/usr/bin/env python
"""Import ESCO skills CSV into jobs.skill_ontology.

Usage:
    uv run scripts/import_esco.py --csv esco_skills.csv --version 1.2.0 [--activate]

The CSV must have columns: conceptUri, preferredLabel, altLabels, description.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--rollback-to")
    args = parser.parse_args()

    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    if args.rollback_to:
        print(f"Rolling back to version {args.rollback_to}")
        supabase.table("skill_ontology").update({"is_active": False}).eq("source_version", args.version).execute()
        supabase.table("skill_ontology").update({"is_active": True}).eq("source_version", args.rollback_to).execute()
        print("Done.")
        return

    rows = []
    with open(args.csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            uri = row.get("conceptUri", "")
            skill_id = "esco:" + uri.split("/")[-1] if uri else ""
            alt_labels_raw = row.get("altLabels", "")
            alt_labels = [a.strip() for a in alt_labels_raw.split("|") if a.strip()] if alt_labels_raw else []
            rows.append({
                "skill_id": skill_id,
                "source": "esco",
                "source_uri": uri,
                "preferred_label": row.get("preferredLabel", ""),
                "alt_labels": alt_labels,
                "description": row.get("description", ""),
                "source_version": args.version,
                "is_active": bool(args.activate),
            })

    chunk = 200
    inserted = 0
    for i in range(0, len(rows), chunk):
        batch = rows[i:i + chunk]
        try:
            supabase.table("skill_ontology").upsert(batch, on_conflict="skill_id,source_version").execute()
            inserted += len(batch)
        except Exception as exc:
            print(f"  batch {i // chunk} failed: {exc}")
        print(f"  inserted {inserted}/{len(rows)}")

    if args.activate:
        print(f"Version {args.version} activated.")
    print(f"Done. {inserted} rows imported.")


if __name__ == "__main__":
    main()
