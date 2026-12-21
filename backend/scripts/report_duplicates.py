"""READ-ONLY report of pre-existing duplicates (safe to run against production).

Lists, per user:
  * subjects whose names differ only by letter case (e.g. "QA Biology" / "qa biology")
  * documents with the same file name + page count in the same subject (likely re-uploads)

It never writes. Clean up through the app: rename/merge subjects with PATCH /subjects/rename
and remove extra copies with DELETE /documents/{doc_id}.

Usage (from backend/):   DATABASE_URL=postgresql://...  python -m scripts.report_duplicates
                         python -m scripts.report_duplicates --sqlite ./data/metadata.db
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

from app.db.sqlite_store import SQLiteStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="./data/metadata.db", help="SQLite file when DATABASE_URL is unset")
    args = ap.parse_args()
    store = SQLiteStore(Path(args.sqlite), database_url=os.getenv("DATABASE_URL") or None)

    with store._connect() as conn:
        subjects = conn.execute("SELECT user_id, name FROM subjects").fetchall()
        docs = conn.execute(
            "SELECT user_id, doc_id, file_name, subject, page_count, created_at FROM documents"
        ).fetchall()

    by_subject: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in subjects:
        by_subject[(r["user_id"], r["name"].lower())].add(r["name"])
    for r in docs:
        by_subject[(r["user_id"], r["subject"].lower())].add(r["subject"])
    print("== Subjects that differ only by case ==")
    found = False
    for (uid, _), names in sorted(by_subject.items()):
        if len(names) > 1:
            found = True
            print(f"user {uid[:8]}: {sorted(names)}")
    if not found:
        print("none")

    groups: dict[tuple[str, str, str, int], list] = defaultdict(list)
    for r in docs:
        groups[(r["user_id"], r["subject"].lower(), r["file_name"], r["page_count"])].append(r)
    print("\n== Likely duplicate documents (same subject, file name, page count) ==")
    found = False
    for (uid, subj, fname, pages), rows in sorted(groups.items()):
        if len(rows) > 1:
            found = True
            rows.sort(key=lambda x: str(x["created_at"]))
            print(f"user {uid[:8]} | {subj} | {fname} | {pages}p -> keep {rows[0]['doc_id']}, extra: "
                  + ", ".join(r["doc_id"] for r in rows[1:]))
    if not found:
        print("none")


if __name__ == "__main__":
    main()
