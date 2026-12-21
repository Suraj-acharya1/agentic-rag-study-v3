from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence


@dataclass
class UserRecord:
    user_id: str
    email: str
    display_name: str
    password_hash: str
    created_at: str


@dataclass
class DocumentRecord:
    doc_id: str
    file_name: str
    subject: str
    file_path: str
    page_count: int
    scanned_pages: list[int]
    ocr_pages: list[int]
    warnings: list[str]
    created_at: str
    user_id: str = "default"
    ready_for_chat: bool = True
    indexed_vectors: bool = True
    status: str = "ready_bm25"
    storage_path: str = ""


@dataclass
class ParentChunkRecord:
    parent_id: str
    doc_id: str
    subject: str
    file_name: str
    page_number: int
    page_numbers: list[int]
    heading: str
    content: str
    token_count: int
    user_id: str = "default"


@dataclass
class ChildChunkRecord:
    child_id: str
    parent_id: str
    doc_id: str
    subject: str
    file_name: str
    page_number: int
    page_numbers: list[int]
    heading: str
    content: str
    token_count: int
    user_id: str = "default"



def _normalize_subject_filter(subject: Optional[str]) -> Optional[str]:
    clean = (subject or "").strip()
    if not clean or clean.lower() == "all":
        return None
    return clean


def _translate_sql_for_postgres(sql: str) -> str:
    """Translate SQLite-style SQL statements and ? placeholders for psycopg3 PostgreSQL."""
    s = sql.strip()
    upper = s.upper()
    if upper.startswith("PRAGMA "):
        return "SELECT 1"

    # Translate INSERT OR IGNORE INTO ...
    if upper.startswith("INSERT OR IGNORE INTO"):
        s = re.sub(r"(?i)^INSERT\s+OR\s+IGNORE\s+INTO", "INSERT INTO", s, count=1)
        if "ON CONFLICT" not in upper:
            s = s.rstrip(";") + " ON CONFLICT DO NOTHING"

    # Translate INSERT OR REPLACE INTO known tables
    elif upper.startswith("INSERT OR REPLACE INTO"):
        s = re.sub(r"(?i)^INSERT\s+OR\s+REPLACE\s+INTO", "INSERT INTO", s, count=1)
        if "INTO messages" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (message_id) DO UPDATE SET "
                "content = EXCLUDED.content, citations_json = EXCLUDED.citations_json, "
                "traces_json = EXCLUDED.traces_json, model = EXCLUDED.model, retries = EXCLUDED.retries"
            )
        elif "INTO password_resets" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (email) DO UPDATE SET "
                "code_hash = EXCLUDED.code_hash, expires_at = EXCLUDED.expires_at, "
                "attempts = EXCLUDED.attempts, created_at = EXCLUDED.created_at"
            )
        elif "INTO documents" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (doc_id) DO UPDATE SET "
                "file_name = EXCLUDED.file_name, subject = EXCLUDED.subject, "
                "file_path = EXCLUDED.file_path, page_count = EXCLUDED.page_count, "
                "scanned_pages = EXCLUDED.scanned_pages, ocr_pages = EXCLUDED.ocr_pages, "
                "warnings = EXCLUDED.warnings, ready_for_chat = EXCLUDED.ready_for_chat, "
                "indexed_vectors = EXCLUDED.indexed_vectors, status = EXCLUDED.status"
            )
        elif "INTO parent_chunks" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (parent_id) DO UPDATE SET "
                "subject = EXCLUDED.subject, heading = EXCLUDED.heading, "
                "content = EXCLUDED.content, token_count = EXCLUDED.token_count"
            )
        elif "INTO child_chunks" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (child_id) DO UPDATE SET "
                "subject = EXCLUDED.subject, heading = EXCLUDED.heading, "
                "content = EXCLUDED.content, token_count = EXCLUDED.token_count"
            )
        elif "INTO saved_citations" in s:
            s = s.rstrip(";") + (
                " ON CONFLICT (citation_id) DO UPDATE SET "
                "snippet = EXCLUDED.snippet, query = EXCLUDED.query, saved_at = EXCLUDED.saved_at"
            )
        else:
            s = s.rstrip(";") + " ON CONFLICT DO NOTHING"

    # Replace ? placeholders with %s (outside single-quoted string literals)
    out: list[str] = []
    in_single = False
    for ch in s:
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
    return "".join(out)


class _PgRow(dict):
    """Dict-like row that also supports integer indexing like sqlite3.Row (e.g., row[0])."""

    def __init__(self, mapping: dict[str, Any]):
        super().__init__(mapping)
        self._values = list(mapping.values())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


class _PgCompatCursor:
    def __init__(self, cur: Any):
        self._cur = cur

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount or 0)

    def fetchone(self) -> Optional[_PgRow]:
        row = self._cur.fetchone()
        if row is None:
            return None
        return _PgRow(row) if isinstance(row, dict) else row

    def fetchall(self) -> list[_PgRow]:
        rows = self._cur.fetchall()
        return [_PgRow(r) if isinstance(r, dict) else r for r in rows]


class _PgCompatConnection:
    def __init__(self, conn: Any):
        self._conn = conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> _PgCompatCursor:
        pg_sql = _translate_sql_for_postgres(sql)
        cur = self._conn.execute(pg_sql, tuple(params) if params else None)
        return _PgCompatCursor(cur)

    def executemany(self, sql: str, seq_of_params: Sequence[Sequence[Any]]) -> _PgCompatCursor:
        pg_sql = _translate_sql_for_postgres(sql)
        with self._conn.cursor() as cur:
            cur.executemany(pg_sql, [tuple(p) for p in seq_of_params])
            return _PgCompatCursor(cur)

    def executescript(self, script: str) -> None:
        for stmt in script.split(";"):
            clean = stmt.strip()
            if not clean:
                continue
            pg_sql = _translate_sql_for_postgres(clean)
            if pg_sql == "SELECT 1":
                continue
            self._conn.execute(pg_sql)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


class SQLiteStore:
    """
    Relational persistence layer (SQLite with PostgreSQL-ready schema via DATABASE_URL)
    enforcing strict per-user isolation across users, documents, chunks, subjects,
    conversations, messages, study_activity, feedback, flashcard_decks, and shares.
    """

    def __init__(
        self,
        db_path: Path | str,
        database_url: Optional[str] = None,
    ) -> None:
        self.database_url = (database_url or "").strip() or None
        self.is_postgres = bool(
            self.database_url
            and self.database_url.lower().startswith(("postgres://", "postgresql://"))
        )
        if self.database_url and self.database_url.startswith("sqlite:///"):
            resolved = self.database_url[len("sqlite:///") :]
            self.db_path = Path(resolved)
        else:
            self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            raw_conn = psycopg.connect(
                self.database_url,
                row_factory=dict_row,
                connect_timeout=15,
            )
            conn = _PgCompatConnection(raw_conn)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return

        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_column(
        self,
        conn: Any,
        table: str,
        column: str,
        col_def: str,
    ) -> None:
        if self.is_postgres:
            conn.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_def}"
            )
            return
        cols = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if cols and column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def};")

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_users_email
                    ON users(email);

                CREATE TABLE IF NOT EXISTS password_resets (
                    email TEXT PRIMARY KEY,
                    code_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subjects (
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, name)
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    file_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    scanned_pages TEXT NOT NULL DEFAULT '[]',
                    ocr_pages TEXT NOT NULL DEFAULT '[]',
                    warnings TEXT NOT NULL DEFAULT '[]',
                    ready_for_chat INTEGER NOT NULL DEFAULT 1,
                    indexed_vectors INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'ready_bm25',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    subject TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    page_numbers TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS child_chunks (
                    child_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    parent_id TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    subject TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    page_numbers TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    subject TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                    ON conversations(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    traces_json TEXT NOT NULL DEFAULT '[]',
                    model TEXT,
                    retries INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                    ON messages(conversation_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS study_activity (
                    activity_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    activity_type TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    score REAL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_study_activity_user_date
                    ON study_activity(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT,
                    message_id TEXT,
                    query TEXT NOT NULL,
                    retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
                    answer TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    citation_confidence REAL,
                    grounded INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_user_date
                    ON feedback(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS flashcard_decks (
                    deck_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    cards_json TEXT NOT NULL DEFAULT '[]',
                    topic_links_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_flashcard_decks_user
                    ON flashcard_decks(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS flashcard_reviews (
                    review_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    card_id TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    front TEXT,
                    rating TEXT NOT NULL,
                    ease_factor REAL NOT NULL DEFAULT 2.5,
                    interval_days INTEGER NOT NULL DEFAULT 1,
                    repetitions INTEGER NOT NULL DEFAULT 0,
                    next_review_at TEXT NOT NULL,
                    last_reviewed_at TEXT NOT NULL,
                    UNIQUE(user_id, card_id)
                );

                CREATE INDEX IF NOT EXISTS idx_flashcard_reviews_user_due
                    ON flashcard_reviews(user_id, next_review_at ASC);

                CREATE TABLE IF NOT EXISTS quiz_sessions (
                    quiz_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    questions_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_quiz_sessions_user
                    ON quiz_sessions(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS shares (
                    share_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    subject TEXT,
                    messages_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS upload_hashes (
                    user_id TEXT NOT NULL,
                    subject_key TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, subject_key, content_hash)
                );
                """
            )
            self._ensure_column(conn, "shares", "expires_at", "TEXT")
            self._ensure_column(conn, "quiz_sessions", "result_json", "TEXT")

            # Idempotent migrations for existing Sprint 1-3 SQLite files
            for tbl in ("documents", "parent_chunks", "child_chunks", "shares"):
                self._ensure_column(conn, tbl, "user_id", "TEXT NOT NULL DEFAULT 'default'")
            self._ensure_column(conn, "documents", "ready_for_chat", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "documents", "indexed_vectors", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "documents", "status", "TEXT NOT NULL DEFAULT 'ready_bm25'")
            self._ensure_column(conn, "documents", "storage_path", "TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_citations (
                    citation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    page_numbers TEXT NOT NULL DEFAULT '[]',
                    section_heading TEXT NOT NULL DEFAULT '',
                    parent_id TEXT NOT NULL DEFAULT '',
                    child_id TEXT NOT NULL DEFAULT '',
                    source_id INTEGER NOT NULL DEFAULT 1,
                    rerank_score REAL NOT NULL DEFAULT 0.0,
                    snippet TEXT NOT NULL DEFAULT '',
                    query TEXT DEFAULT '',
                    saved_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_saved_citations_user
                    ON saved_citations(user_id, saved_at)
                """
            )

            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_subject
                    ON documents(subject);
                CREATE INDEX IF NOT EXISTS idx_documents_user_subject
                    ON documents(user_id, subject);
                CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_page
                    ON parent_chunks(doc_id, page_number);
                CREATE INDEX IF NOT EXISTS idx_parent_chunks_user_doc
                    ON parent_chunks(user_id, doc_id, page_number);
                CREATE INDEX IF NOT EXISTS idx_child_chunks_subject_doc
                    ON child_chunks(subject, doc_id);
                CREATE INDEX IF NOT EXISTS idx_child_chunks_user_subject_doc
                    ON child_chunks(user_id, subject, doc_id);
                """
            )

    # ── Users ─────────────────────────────────────────────────────────────────

    def create_user(
        self,
        user_id: str,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> UserRecord:
        clean_email = (email or "").strip().lower()
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, email, display_name, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, clean_email, display_name, password_hash, created_at),
            )
        return UserRecord(
            user_id=user_id,
            email=clean_email,
            display_name=display_name,
            password_hash=password_hash,
            created_at=created_at,
        )

    def upsert_user(
        self,
        *,
        user_id: str,
        email: str,
        display_name: str,
        password_hash: str,
        created_at: Optional[str] = None,
    ) -> UserRecord:
        clean_email = (email or "").strip().lower()
        ts = (created_at or "").strip() or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, email, display_name, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    user_id = excluded.user_id,
                    display_name = excluded.display_name,
                    password_hash = excluded.password_hash
                """,
                (user_id, clean_email, display_name, password_hash, ts),
            )
        return UserRecord(
            user_id=user_id,
            email=clean_email,
            display_name=display_name,
            password_hash=password_hash,
            created_at=ts,
        )

    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        clean = (email or "").strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (clean,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            password_hash=str(row["password_hash"]),
            created_at=str(row["created_at"]),
        )

    def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            password_hash=str(row["password_hash"]),
            created_at=str(row["created_at"]),
        )

    def update_user_password(
        self,
        email: str,
        password_hash: str,
    ) -> Optional[UserRecord]:
        clean = (email or "").strip().lower()
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE email = ?",
                (password_hash, clean),
            )
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (clean,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            password_hash=str(row["password_hash"]),
            created_at=str(row["created_at"]),
        )

    def save_password_reset(
        self,
        *,
        email: str,
        code_hash: str,
        expires_at: str,
    ) -> None:
        clean = (email or "").strip().lower()
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO password_resets (email, code_hash, expires_at, attempts, created_at)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(email) DO UPDATE SET
                    code_hash = excluded.code_hash,
                    expires_at = excluded.expires_at,
                    attempts = 0,
                    created_at = excluded.created_at
                """,
                (clean, code_hash, expires_at, now),
            )

    def get_password_reset(self, email: str) -> Optional[dict[str, Any]]:
        clean = (email or "").strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM password_resets WHERE email = ?",
                (clean,),
            ).fetchone()
        if row is None:
            return None
        return {
            "email": str(row["email"]),
            "code_hash": str(row["code_hash"]),
            "expires_at": str(row["expires_at"]),
            "attempts": int(row["attempts"]),
            "created_at": str(row["created_at"]),
        }

    def increment_password_reset_attempts(self, email: str) -> int:
        clean = (email or "").strip().lower()
        with self._connect() as conn:
            conn.execute(
                "UPDATE password_resets SET attempts = attempts + 1 WHERE email = ?",
                (clean,),
            )
            row = conn.execute(
                "SELECT attempts FROM password_resets WHERE email = ?",
                (clean,),
            ).fetchone()
        return int(row["attempts"]) if row is not None else 0

    def delete_password_reset(self, email: str) -> None:
        clean = (email or "").strip().lower()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM password_resets WHERE email = ?",
                (clean,),
            )

    # ── Documents & Chunks ────────────────────────────────────────────────────

    def save_document(
        self,
        doc_id: str,
        file_name: str,
        subject: str,
        file_path: str,
        page_count: int,
        scanned_pages: Sequence[int] = (),
        ocr_pages: Sequence[int] = (),
        warnings: Sequence[str] = (),
        user_id: str = "default",
        ready_for_chat: bool = True,
        indexed_vectors: bool = True,
        status: str = "ready_bm25",
    ) -> DocumentRecord:
        created_at = datetime.now(timezone.utc).isoformat()
        scanned_list = list(scanned_pages)
        ocr_list = list(ocr_pages)
        warnings_list = list(warnings)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO subjects (user_id, name, pinned, created_at)
                VALUES (?, ?, 0, ?)
                """,
                (user_id, subject, created_at),
            )
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, user_id, file_name, subject, file_path, page_count,
                    scanned_pages, ocr_pages, warnings, ready_for_chat, indexed_vectors, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    user_id,
                    file_name,
                    subject,
                    file_path,
                    page_count,
                    json.dumps(scanned_list),
                    json.dumps(ocr_list),
                    json.dumps(warnings_list),
                    1 if ready_for_chat else 0,
                    1 if indexed_vectors else 0,
                    status,
                    created_at,
                ),
            )

        return DocumentRecord(
            doc_id=doc_id,
            file_name=file_name,
            subject=subject,
            file_path=file_path,
            page_count=page_count,
            scanned_pages=scanned_list,
            ocr_pages=ocr_list,
            warnings=warnings_list,
            created_at=created_at,
            user_id=user_id,
            ready_for_chat=ready_for_chat,
            indexed_vectors=indexed_vectors,
            status=status,
        )

    def mark_document_indexed(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
        *,
        ready_for_chat: bool = True,
        indexed_vectors: bool = True,
        status: str = "indexed",
    ) -> None:
        with self._connect() as conn:
            if user_id:
                conn.execute(
                    """
                    UPDATE documents
                    SET ready_for_chat = ?, indexed_vectors = ?, status = ?
                    WHERE doc_id = ? AND user_id = ?
                    """,
                    (1 if ready_for_chat else 0, 1 if indexed_vectors else 0, status, doc_id, user_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents
                    SET ready_for_chat = ?, indexed_vectors = ?, status = ?
                    WHERE doc_id = ?
                    """,
                    (1 if ready_for_chat else 0, 1 if indexed_vectors else 0, status, doc_id),
                )

    def get_scoped_char_count(
        self,
        *,
        doc_ids: Optional[Sequence[str]] = None,
        subject: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if doc_ids:
            unique_ids = list(dict.fromkeys(d for d in doc_ids if d))
            if unique_ids:
                placeholders = ",".join("?" for _ in unique_ids)
                clauses.append(f"doc_id IN ({placeholders})")
                params.extend(unique_ids)
        elif subject and subject.strip() and subject.strip().lower() != "all":
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(subject.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT COALESCE(SUM(LENGTH(content)), 0) FROM parent_chunks {where_sql}",
                params,
            ).fetchone()
        return int(row[0] or 0) if row is not None else 0

    def save_parent_chunks(
        self,
        parents: Sequence[ParentChunkRecord],
        user_id: Optional[str] = None,
    ) -> None:
        if not parents:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO parent_chunks (
                    parent_id, user_id, doc_id, subject, file_name,
                    page_number, page_numbers, heading, content, token_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.parent_id,
                        user_id or p.user_id,
                        p.doc_id,
                        p.subject,
                        p.file_name,
                        p.page_number,
                        json.dumps(p.page_numbers),
                        p.heading,
                        p.content,
                        p.token_count,
                    )
                    for p in parents
                ],
            )

    def save_child_chunks(
        self,
        children: Sequence[ChildChunkRecord],
        user_id: Optional[str] = None,
    ) -> None:
        if not children:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO child_chunks (
                    child_id, user_id, parent_id, doc_id, subject, file_name,
                    page_number, page_numbers, heading, content, token_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.child_id,
                        user_id or c.user_id,
                        c.parent_id,
                        c.doc_id,
                        c.subject,
                        c.file_name,
                        c.page_number,
                        json.dumps(c.page_numbers),
                        c.heading,
                        c.content,
                        c.token_count,
                    )
                    for c in children
                ],
            )

    def get_document(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
    ) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT * FROM documents WHERE doc_id = ? AND user_id = ?",
                    (doc_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
        if row is None:
            return None
        return self._row_to_document(row)

    def list_documents(
        self,
        subject: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> list[DocumentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        norm_subject = _normalize_subject_filter(subject)
        if norm_subject:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(norm_subject)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents {where_sql} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def get_parent_chunks_by_ids(
        self,
        parent_ids: Sequence[str],
        user_id: Optional[str] = None,
    ) -> dict[str, ParentChunkRecord]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        params: list[Any] = list(unique_ids)
        user_clause = ""
        if user_id:
            user_clause = " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders}){user_clause}",
                params,
            ).fetchall()
        return {
            row["parent_id"]: self._row_to_parent(row)
            for row in rows
        }

    def list_parent_chunks(
        self,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> list[ParentChunkRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        norm_subject = _normalize_subject_filter(subject)
        if norm_subject:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(norm_subject)
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks {where_sql} ORDER BY doc_id ASC, page_number ASC, parent_id ASC",
                params,
            ).fetchall()

        return [self._row_to_parent(row) for row in rows]

    def list_child_chunks(
        self,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> list[ChildChunkRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        norm_subject = _normalize_subject_filter(subject)
        if norm_subject:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(norm_subject)
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM child_chunks {where_sql} ORDER BY page_number ASC, child_id ASC",
                params,
            ).fetchall()

        return [self._row_to_child(row) for row in rows]

    def delete_document(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
    ) -> int:
        with self._connect() as conn:
            if user_id:
                cur = conn.execute(
                    "DELETE FROM documents WHERE doc_id = ? AND user_id = ?",
                    (doc_id, user_id),
                )
            else:
                cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            removed = int(cur.rowcount)
            conn.execute("DELETE FROM upload_hashes WHERE doc_id = ?", (doc_id,))
            return removed

    # ── Subjects ──────────────────────────────────────────────────────────────

    def upsert_subject(
        self,
        user_id: str,
        name: str,
        pinned: Optional[bool] = None,
    ) -> None:
        clean = self.canonical_subject_name(user_id, name.strip())
        if not clean:
            return
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO subjects (user_id, name, pinned, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, clean, 1 if pinned else 0, created_at),
            )
            if pinned is not None:
                conn.execute(
                    "UPDATE subjects SET pinned = ? WHERE user_id = ? AND name = ?",
                    (1 if pinned else 0, user_id, clean),
                )

    def canonical_subject_name(self, user_id: str, name: str) -> str:
        """Return the existing spelling of a subject (case-insensitive) or `name` if new."""
        clean = (name or "").strip()
        if not clean:
            return clean
        with self._connect() as conn:
            row = conn.execute(
                "SELECT name FROM subjects WHERE user_id = ? AND LOWER(name) = LOWER(?) "
                "ORDER BY created_at ASC LIMIT 1",
                (user_id, clean),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT subject AS name FROM documents WHERE user_id = ? AND LOWER(subject) = LOWER(?) "
                    "ORDER BY created_at ASC LIMIT 1",
                    (user_id, clean),
                ).fetchone()
        return str(row["name"]) if row is not None else clean

    def subject_exists(self, user_id: str, name: str) -> bool:
        """True if the user has a subject folder or any document under `name` (case-insensitive)."""
        clean = (name or "").strip()
        if not clean:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM subjects WHERE user_id = ? AND LOWER(name) = LOWER(?) LIMIT 1",
                (user_id, clean),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT 1 FROM documents WHERE user_id = ? AND LOWER(subject) = LOWER(?) LIMIT 1",
                    (user_id, clean),
                ).fetchone()
        return row is not None

    def register_upload_hash(
        self, *, user_id: str, subject: str, content_hash: str, doc_id: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM upload_hashes WHERE user_id = ? AND subject_key = ? AND content_hash = ?",
                (user_id, subject.lower(), content_hash),
            )
            conn.execute(
                """
                INSERT INTO upload_hashes (user_id, subject_key, content_hash, doc_id, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    subject.lower(),
                    content_hash,
                    doc_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def find_duplicate_document(
        self, *, user_id: str, subject: str, content_hash: str
    ) -> Optional[DocumentRecord]:
        """Existing, still-present document with identical bytes in the same subject."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT doc_id FROM upload_hashes "
                "WHERE user_id = ? AND subject_key = ? AND content_hash = ?",
                (user_id, subject.lower(), content_hash),
            ).fetchone()
        if row is None:
            return None
        doc = self.get_document(str(row["doc_id"]), user_id=user_id)
        if doc is None or not doc.ready_for_chat:
            return None  # stale entry (document deleted) or still processing
        return doc

    def find_inflight_upload(
        self, *, user_id: str, subject: str, content_hash: str, max_age_s: int = 600
    ) -> Optional[str]:
        """doc_id of an identical upload registered recently that is not ready yet, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT doc_id, created_at FROM upload_hashes "
                "WHERE user_id = ? AND subject_key = ? AND content_hash = ?",
                (user_id, subject.lower(), content_hash),
            ).fetchone()
        if row is None:
            return None
        try:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(str(row["created_at"]))).total_seconds()
        except ValueError:
            return None
        if age > max_age_s:
            return None
        doc = self.get_document(str(row["doc_id"]), user_id=user_id)
        if doc is not None and doc.ready_for_chat:
            return None  # finished: handled by find_duplicate_document
        return str(row["doc_id"])

    def count_child_chunks(self, user_id: Optional[str] = None) -> int:
        with self._connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT COUNT(*) FROM child_chunks WHERE user_id = ?", (user_id,)
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM child_chunks").fetchone()
        return int(row[0])

    def delete_subject_folder(self, user_id: str, name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM subjects WHERE user_id = ? AND LOWER(name) = LOWER(?)",
                (user_id, name),
            )
            conn.execute(
                "UPDATE conversations SET subject = NULL WHERE user_id = ? AND LOWER(subject) = LOWER(?)",
                (user_id, name),
            )

    def rename_subject(
        self,
        old_subject: str,
        new_subject: str,
        user_id: Optional[str] = None,
    ) -> int:
        old_prefix = f"[{old_subject} | "
        new_prefix = f"[{new_subject} | "
        with self._connect() as conn:
            if user_id:
                existing_subj = conn.execute(
                    "SELECT pinned FROM subjects WHERE user_id = ? AND LOWER(name) = LOWER(?)",
                    (user_id, old_subject),
                ).fetchone()
                was_pinned = int(existing_subj["pinned"]) if existing_subj else 0
                cur = conn.execute(
                    "UPDATE documents SET subject = ? WHERE LOWER(subject) = LOWER(?) AND user_id = ?",
                    (new_subject, old_subject, user_id),
                )
                conn.execute(
                    "UPDATE conversations SET subject = ? WHERE LOWER(subject) = LOWER(?) AND user_id = ?",
                    (new_subject, old_subject, user_id),
                )
                conn.execute(
                    "UPDATE saved_citations SET subject = ? WHERE LOWER(subject) = LOWER(?) AND user_id = ?",
                    (new_subject, old_subject, user_id),
                )
                conn.execute(
                    "UPDATE flashcard_decks SET subject = ? WHERE LOWER(subject) = LOWER(?) AND user_id = ?",
                    (new_subject, old_subject, user_id),
                )
                conn.execute(
                    "DELETE FROM subjects WHERE user_id = ? AND LOWER(name) = LOWER(?)",
                    (user_id, old_subject),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO subjects (user_id, name, pinned, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, new_subject, was_pinned, datetime.now(timezone.utc).isoformat()),
                )
                for table in ("parent_chunks", "child_chunks"):
                    conn.execute(
                        f"""
                        UPDATE {table}
                        SET subject = ?,
                            content = CASE
                                WHEN substr(content, 1, ?) = ?
                                THEN ? || substr(content, ?)
                                ELSE content
                            END
                        WHERE LOWER(subject) = LOWER(?) AND user_id = ?
                        """,
                        (
                            new_subject,
                            len(old_prefix),
                            old_prefix,
                            new_prefix,
                            len(old_prefix) + 1,
                            old_subject,
                            user_id,
                        ),
                    )
            else:
                cur = conn.execute(
                    "UPDATE documents SET subject = ? WHERE subject = ?",
                    (new_subject, old_subject),
                )
                for table in ("parent_chunks", "child_chunks"):
                    conn.execute(
                        f"""
                        UPDATE {table}
                        SET subject = ?,
                            content = CASE
                                WHEN substr(content, 1, ?) = ?
                                THEN ? || substr(content, ?)
                                ELSE content
                            END
                        WHERE LOWER(subject) = LOWER(?)
                        """,
                        (
                            new_subject,
                            len(old_prefix),
                            old_prefix,
                            new_prefix,
                            len(old_prefix) + 1,
                            old_subject,
                        ),
                    )
            return int(cur.rowcount)

    def get_subject_counts(
        self,
        user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if user_id:
                doc_rows = conn.execute(
                    """
                    SELECT subject, COUNT(*) AS document_count, COALESCE(SUM(page_count), 0) AS total_pages
                    FROM documents
                    WHERE user_id = ?
                    GROUP BY subject
                    """,
                    (user_id,),
                ).fetchall()
                chat_rows = conn.execute(
                    """
                    SELECT subject, COUNT(*) AS chat_count
                    FROM conversations
                    WHERE user_id = ? AND subject IS NOT NULL AND subject != ''
                    GROUP BY subject
                    """,
                    (user_id,),
                ).fetchall()
                subj_rows = conn.execute(
                    "SELECT name, pinned FROM subjects WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
            else:
                doc_rows = conn.execute(
                    """
                    SELECT subject, COUNT(*) AS document_count, COALESCE(SUM(page_count), 0) AS total_pages
                    FROM documents
                    GROUP BY subject
                    """
                ).fetchall()
                chat_rows = []
                subj_rows = []

        merged: dict[str, dict[str, Any]] = {}
        for row in subj_rows:
            name = str(row["name"])
            merged[name] = {
                "subject": name,
                "document_count": 0,
                "total_pages": 0,
                "chat_count": 0,
                "pinned": bool(row["pinned"]),
            }
        for row in doc_rows:
            name = str(row["subject"])
            entry = merged.setdefault(
                name,
                {
                    "subject": name,
                    "document_count": 0,
                    "total_pages": 0,
                    "chat_count": 0,
                    "pinned": False,
                },
            )
            entry["document_count"] = int(row["document_count"])
            entry["total_pages"] = int(row["total_pages"])
        for row in chat_rows:
            name = str(row["subject"])
            entry = merged.setdefault(
                name,
                {
                    "subject": name,
                    "document_count": 0,
                    "total_pages": 0,
                    "chat_count": 0,
                    "pinned": False,
                },
            )
            entry["chat_count"] = int(row["chat_count"])

        return sorted(
            merged.values(),
            key=lambda item: (not item["pinned"], item["subject"].lower()),
        )

    # ── Conversations & Messages ──────────────────────────────────────────────

    def list_conversations(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            convs = conn.execute(
                """
                SELECT * FROM conversations
                WHERE user_id = ?
                ORDER BY pinned DESC, updated_at DESC
                """,
                (user_id,),
            ).fetchall()
            if not convs:
                return []
            conv_ids = [str(c["conversation_id"]) for c in convs]
            placeholders = ",".join("?" for _ in conv_ids)
            msg_rows = conn.execute(
                f"""
                SELECT * FROM messages
                WHERE user_id = ? AND conversation_id IN ({placeholders})
                ORDER BY created_at ASC, message_id ASC
                """,
                [user_id, *conv_ids],
            ).fetchall()

        msgs_by_conv: dict[str, list[dict[str, Any]]] = {}
        for m in msg_rows:
            cid = str(m["conversation_id"])
            msgs_by_conv.setdefault(cid, []).append(
                {
                    "id": str(m["message_id"]),
                    "role": str(m["role"]),
                    "content": str(m["content"]),
                    "citations": json.loads(m["citations_json"] or "[]"),
                    "traces": json.loads(m["traces_json"] or "[]"),
                    "model": m["model"],
                    "retries": int(m["retries"] or 0),
                    "created_at": str(m["created_at"]),
                }
            )

        return [
            {
                "id": str(c["conversation_id"]),
                "title": str(c["title"]),
                "subject": c["subject"],
                "pinned": bool(c["pinned"]),
                "created_at": str(c["created_at"]),
                "updated_at": str(c["updated_at"]),
                "messages": msgs_by_conv.get(str(c["conversation_id"]), []),
            }
            for c in convs
        ]

    def get_conversation(
        self,
        conversation_id: str,
        user_id: str,
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            c = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if c is None:
                return None
            msg_rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY created_at ASC, message_id ASC
                """,
                (conversation_id, user_id),
            ).fetchall()
        return {
            "id": str(c["conversation_id"]),
            "title": str(c["title"]),
            "subject": c["subject"],
            "pinned": bool(c["pinned"]),
            "created_at": str(c["created_at"]),
            "updated_at": str(c["updated_at"]),
            "messages": [
                {
                    "id": str(m["message_id"]),
                    "role": str(m["role"]),
                    "content": str(m["content"]),
                    "citations": json.loads(m["citations_json"] or "[]"),
                    "traces": json.loads(m["traces_json"] or "[]"),
                    "model": m["model"],
                    "retries": int(m["retries"] or 0),
                    "created_at": str(m["created_at"]),
                }
                for m in msg_rows
            ],
        }

    def upsert_conversation(
        self,
        conversation_id: str,
        user_id: str,
        title: str,
        subject: Optional[str] = None,
        pinned: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing is not None:
                if str(existing["user_id"]) != user_id:
                    raise PermissionError("Conversation belongs to another user.")
                conn.execute(
                    """
                    UPDATE conversations
                    SET title = ?, subject = COALESCE(?, subject), updated_at = ?
                    WHERE conversation_id = ? AND user_id = ?
                    """,
                    (title, subject, now, conversation_id, user_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, user_id, title, subject, pinned, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conversation_id, user_id, title, subject, 1 if pinned else 0, now, now),
                )
        return self.get_conversation(conversation_id, user_id) or {}

    def append_message(
        self,
        *,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
        citations: Sequence[dict[str, Any]] = (),
        traces: Sequence[dict[str, Any]] = (),
        model: Optional[str] = None,
        retries: int = 0,
        message_id: Optional[str] = None,
    ) -> dict[str, Any]:
        mid = message_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO messages (
                    message_id, conversation_id, user_id, role, content,
                    citations_json, traces_json, model, retries, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    user_id,
                    role,
                    content,
                    json.dumps(list(citations)),
                    json.dumps(list(traces)),
                    model,
                    retries,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ? AND user_id = ?",
                (now, conversation_id, user_id),
            )
        return {
            "id": mid,
            "role": role,
            "content": content,
            "citations": list(citations),
            "traces": list(traces),
            "model": model,
            "retries": retries,
            "created_at": now,
        }

    def update_conversation_meta(
        self,
        conversation_id: str,
        user_id: str,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if row is None:
                return None
            new_title = title.strip() if title and title.strip() else str(row["title"])
            new_pinned = (1 if pinned else 0) if pinned is not None else int(row["pinned"])
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, pinned = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
                """,
                (new_title, new_pinned, now, conversation_id, user_id),
            )
        return self.get_conversation(conversation_id, user_id)

    def delete_conversation(self, conversation_id: str, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return int(cur.rowcount)

    # ── Flashcard Decks, SM-2 Reviews, Quizzes, Galaxy, Study Activity & Feedback

    def list_galaxy_chunks(
        self,
        *,
        user_id: str,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        limit: int = 400,
    ) -> list[dict[str, Any]]:
        """
        Return user-scoped document chunks with deterministic subject/document-clustered 3D
        coordinates (x, y, z in [-1, 1]) for the interactive 3D Knowledge Galaxy.
        """
        sql = (
            "SELECT child_id, parent_id, doc_id, subject, file_name, page_number, heading, token_count "
            "FROM child_chunks WHERE user_id = ?"
        )
        params: list[Any] = [user_id]
        norm_subject = _normalize_subject_filter(subject)
        if norm_subject:
            sql += " AND LOWER(subject) = LOWER(?)"
            params.append(norm_subject)
        if doc_id and doc_id.strip():
            sql += " AND doc_id = ?"
            params.append(doc_id.strip())
        sql += " ORDER BY subject ASC, doc_id ASC, page_number ASC LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        subjects = sorted({str(r["subject"] or "General") for r in rows})
        subj_index = {s: idx for idx, s in enumerate(subjects)}
        subj_total = max(1, len(subjects))

        points: list[dict[str, Any]] = []
        for row in rows:
            cid = str(row["child_id"])
            subj = str(row["subject"] or "General")
            s_idx = subj_index.get(subj, 0)
            # Cluster center on a tilted spherical shell per Subject
            base_angle = (2.0 * math.pi * s_idx) / subj_total
            base_elev = 0.28 * math.sin(s_idx * 1.7)
            cluster_r = 0.52 if subj_total > 1 else 0.0
            cx = cluster_r * math.cos(base_angle)
            cz = cluster_r * math.sin(base_angle)
            cy = base_elev

            digest = hashlib.md5(cid.encode("utf-8")).digest()
            u1 = (int.from_bytes(digest[0:4], "big") / 0xFFFFFFFF) * 2.0 - 1.0
            u2 = (int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF) * 2.0 - 1.0
            u3 = (int.from_bytes(digest[8:12], "big") / 0xFFFFFFFF) * 2.0 - 1.0
            spread = 0.36 if subj_total > 1 else 0.72
            page_bias = ((int(row["page_number"]) % 12) - 5.5) * 0.018

            points.append(
                {
                    "child_id": cid,
                    "parent_id": str(row["parent_id"]),
                    "doc_id": str(row["doc_id"]),
                    "subject": subj,
                    "file_name": str(row["file_name"]),
                    "page_number": int(row["page_number"]),
                    "heading": str(row["heading"]),
                    "token_count": int(row["token_count"]),
                    "x": round(max(-1.0, min(1.0, cx + u1 * spread)), 4),
                    "y": round(max(-1.0, min(1.0, cy + u2 * spread + page_bias)), 4),
                    "z": round(max(-1.0, min(1.0, cz + u3 * spread)), 4),
                }
            )
        return points

    def schedule_flashcard_review(
        self,
        *,
        user_id: str,
        card_id: str,
        rating: str,
        subject: Optional[str] = None,
        topic: Optional[str] = None,
        front: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Update SM-2 spaced repetition state for a card rated 'again', 'good', or 'easy'.
        """
        norm_rating = rating.strip().lower()
        if norm_rating not in {"again", "good", "easy"}:
            raise ValueError("Rating must be 'again', 'good', or 'easy'.")

        quality_map = {"again": 1, "good": 4, "easy": 5}
        q = quality_map[norm_rating]
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM flashcard_reviews WHERE user_id = ? AND card_id = ?",
                (user_id, card_id),
            ).fetchone()

            if existing is not None:
                review_id = str(existing["review_id"])
                ef = float(existing["ease_factor"])
                prev_interval = int(existing["interval_days"])
                reps = int(existing["repetitions"])
            else:
                review_id = str(uuid.uuid4())
                ef = 2.5
                prev_interval = 0
                reps = 0

            if norm_rating == "again":
                new_reps = 0
                new_interval = 0
                new_ef = max(1.3, round(ef - 0.2, 2))
                next_due = now + timedelta(minutes=10)
            else:
                ef_calc = ef + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
                new_ef = max(1.3, round(ef_calc, 2))
                new_reps = reps + 1
                if new_reps == 1:
                    new_interval = 4 if norm_rating == "easy" else 1
                elif new_reps == 2:
                    new_interval = 10 if norm_rating == "easy" else 6
                else:
                    mult = 1.3 if norm_rating == "easy" else 1.0
                    new_interval = max(1, round(max(1, prev_interval) * new_ef * mult))
                next_due = now + timedelta(days=new_interval)

            next_due_iso = next_due.isoformat()
            conn.execute(
                """
                INSERT INTO flashcard_reviews (
                    review_id, user_id, card_id, subject, topic, front, rating,
                    ease_factor, interval_days, repetitions, next_review_at, last_reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, card_id) DO UPDATE SET
                    subject = COALESCE(excluded.subject, flashcard_reviews.subject),
                    topic = COALESCE(excluded.topic, flashcard_reviews.topic),
                    front = COALESCE(excluded.front, flashcard_reviews.front),
                    rating = excluded.rating,
                    ease_factor = excluded.ease_factor,
                    interval_days = excluded.interval_days,
                    repetitions = excluded.repetitions,
                    next_review_at = excluded.next_review_at,
                    last_reviewed_at = excluded.last_reviewed_at
                """,
                (
                    review_id,
                    user_id,
                    card_id,
                    subject,
                    topic,
                    front,
                    norm_rating,
                    new_ef,
                    new_interval,
                    new_reps,
                    next_due_iso,
                    now_iso,
                ),
            )

        self.log_study_activity(
            user_id=user_id,
            activity_type=(
                "flashcard_review_again"
                if norm_rating == "again"
                else "flashcard_got_it"
            ),
            subject=subject,
            topic=topic or (front[:100] if front else card_id),
            metadata={"card_id": card_id, "sm2_rating": norm_rating, "interval_days": new_interval},
        )

        return {
            "review_id": review_id,
            "card_id": card_id,
            "rating": norm_rating,
            "ease_factor": new_ef,
            "interval_days": new_interval,
            "repetitions": new_reps,
            "next_review_at": next_due_iso,
            "last_reviewed_at": now_iso,
        }

    def list_flashcard_reviews(self, user_id: str) -> list[dict[str, Any]]:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM flashcard_reviews
                WHERE user_id = ?
                ORDER BY next_review_at ASC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "review_id": str(r["review_id"]),
                "card_id": str(r["card_id"]),
                "subject": r["subject"],
                "topic": r["topic"],
                "front": r["front"],
                "rating": str(r["rating"]),
                "ease_factor": float(r["ease_factor"]),
                "interval_days": int(r["interval_days"]),
                "repetitions": int(r["repetitions"]),
                "next_review_at": str(r["next_review_at"]),
                "last_reviewed_at": str(r["last_reviewed_at"]),
                "is_due": str(r["next_review_at"]) <= now_iso,
            }
            for r in rows
        ]

    def save_quiz_session(
        self,
        *,
        quiz_id: str,
        user_id: str,
        subject: Optional[str],
        topic: Optional[str],
        questions: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quiz_sessions (quiz_id, user_id, subject, topic, questions_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (quiz_id, user_id, subject, topic, json.dumps(list(questions)), created_at),
            )
        return {
            "quiz_id": quiz_id,
            "subject": subject,
            "topic": topic,
            "questions": list(questions),
            "created_at": created_at,
        }

    def get_quiz_session(self, quiz_id: str, user_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM quiz_sessions WHERE quiz_id = ? AND user_id = ?",
                (quiz_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "quiz_id": str(row["quiz_id"]),
            "subject": row["subject"],
            "topic": row["topic"],
            "questions": json.loads(row["questions_json"] or "[]"),
            "created_at": str(row["created_at"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
        }

    def save_quiz_result(self, quiz_id: str, user_id: str, result: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE quiz_sessions SET result_json = ? WHERE quiz_id = ? AND user_id = ?",
                (json.dumps(result), quiz_id, user_id),
            )

    def save_flashcard_deck(
        self,
        *,
        user_id: str,
        subject: Optional[str],
        topic: Optional[str],
        cards: Sequence[dict[str, Any]],
        topic_links: Sequence[dict[str, Any]],
    ) -> str:
        deck_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO flashcard_decks (
                    deck_id, user_id, subject, topic, cards_json, topic_links_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    deck_id,
                    user_id,
                    subject,
                    topic,
                    json.dumps(list(cards)),
                    json.dumps(list(topic_links)),
                    now,
                ),
            )
        return deck_id

    def list_flashcard_decks(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM flashcard_decks
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT 25
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "deck_id": str(r["deck_id"]),
                "subject": r["subject"],
                "topic": r["topic"],
                "cards": json.loads(r["cards_json"] or "[]"),
                "topic_links": json.loads(r["topic_links_json"] or "[]"),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def log_study_activity(
        self,
        *,
        user_id: str,
        activity_type: str,
        subject: Optional[str] = None,
        topic: Optional[str] = None,
        score: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        activity_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO study_activity (
                    activity_id, user_id, activity_type, subject, topic, score, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    activity_id,
                    user_id,
                    activity_type,
                    subject,
                    topic,
                    score,
                    json.dumps(metadata or {}),
                    created_at,
                ),
            )
        return {
            "activity_id": activity_id,
            "activity_type": activity_type,
            "subject": subject,
            "topic": topic,
            "score": score,
            "created_at": created_at,
        }

    def log_feedback(
        self,
        *,
        user_id: str,
        query: str,
        retrieved_chunks: Sequence[dict[str, Any]],
        answer: str,
        rating: int,
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
        citation_confidence: Optional[float] = None,
        grounded: bool = True,
    ) -> dict[str, Any]:
        feedback_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        norm_rating = 1 if rating >= 0 else -1
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback (
                    feedback_id, user_id, conversation_id, message_id,
                    query, retrieved_chunks_json, answer, rating,
                    citation_confidence, grounded, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    feedback_id,
                    user_id,
                    conversation_id,
                    message_id,
                    query,
                    json.dumps(list(retrieved_chunks)),
                    answer,
                    norm_rating,
                    citation_confidence,
                    1 if grounded else 0,
                    created_at,
                ),
            )
        return {
            "feedback_id": feedback_id,
            "rating": norm_rating,
            "created_at": created_at,
        }

    def list_feedback(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [
            {
                "feedback_id": str(r["feedback_id"]),
                "conversation_id": r["conversation_id"],
                "message_id": r["message_id"],
                "query": str(r["query"]),
                "retrieved_chunks": json.loads(r["retrieved_chunks_json"] or "[]"),
                "answer": str(r["answer"]),
                "rating": int(r["rating"]),
                "citation_confidence": r["citation_confidence"],
                "grounded": bool(r["grounded"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]


    def get_daily_quota_usage(self, user_id: str) -> int:
        """Count today's UTC LLM requests (chat, flashcards, quiz) for free-tier daily quota."""
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM study_activity
                WHERE user_id = ?
                  AND activity_type IN ('chat', 'flashcard_generate', 'quiz')
                  AND created_at >= ?
                """,
                (user_id, today_prefix),
            ).fetchone()
        return int(row["cnt"] or 0) if row is not None else 0

    def get_dashboard_summary(self, user_id: str) -> dict[str, Any]:
        subjects = self.get_subject_counts(user_id=user_id)
        with self._connect() as conn:
            activities = conn.execute(
                "SELECT * FROM study_activity WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
            fb_rows = conn.execute(
                "SELECT rating, citation_confidence, grounded FROM feedback WHERE user_id = ?",
                (user_id,),
            ).fetchall()

        active_dates = sorted(
            {str(a["created_at"])[:10] for a in activities if a["created_at"]},
            reverse=True,
        )
        streak_days = 0
        if active_dates:
            date_set = set(active_dates)
            today = datetime.now(timezone.utc).date()
            cursor = today if today.isoformat() in date_set else today - timedelta(days=1)
            while cursor.isoformat() in date_set:
                streak_days += 1
                cursor -= timedelta(days=1)

        cards_mastered = 0
        cards_review_again = 0
        quiz_scores: list[float] = []
        chat_confidences: list[float] = []
        grounded_chats = 0
        total_chats = 0

        weak_map: dict[tuple[str, str], dict[str, Any]] = {}
        for row in activities:
            atype = str(row["activity_type"])
            subj = str(row["subject"] or "General")
            topic = str(row["topic"] or "").strip()
            meta = json.loads(row["metadata_json"] or "{}")

            if atype == "flashcard_got_it":
                cards_mastered += 1
                if topic:
                    key = (subj, topic)
                    if key in weak_map:
                        weak_map[key]["mastered_count"] += 1
            elif atype == "flashcard_review_again":
                cards_review_again += 1
                label = topic or f"{subj} Flashcards"
                key = (subj, label)
                entry = weak_map.setdefault(
                    key,
                    {
                        "subject": subj,
                        "topic": label,
                        "review_again_count": 0,
                        "mastered_count": 0,
                        "low_quiz_count": 0,
                    },
                )
                entry["review_again_count"] += 1
            elif atype == "quiz":
                score_val = float(row["score"]) if row["score"] is not None else 0.0
                quiz_scores.append(score_val)
                if score_val < 70.0 and not meta.get("has_granular_topics"):
                    label = topic or f"{subj} Quiz"
                    key = (subj, label)
                    entry = weak_map.setdefault(
                        key,
                        {
                            "subject": subj,
                            "topic": label,
                            "review_again_count": 0,
                            "mastered_count": 0,
                            "low_quiz_count": 0,
                        },
                    )
                    entry["low_quiz_count"] += 1
            elif atype == "quiz_weak_topic":
                label = topic or f"{subj} Quiz Topic"
                key = (subj, label)
                entry = weak_map.setdefault(
                    key,
                    {
                        "subject": subj,
                        "topic": label,
                        "review_again_count": 0,
                        "mastered_count": 0,
                        "low_quiz_count": 0,
                    },
                )
                entry["low_quiz_count"] += 1
            elif atype == "chat":
                total_chats += 1
                if meta.get("grounded", True):
                    grounded_chats += 1
                if row["score"] is not None:
                    chat_confidences.append(float(row["score"]))

        weak_areas = []
        for entry in weak_map.values():
            priority = (
                entry["review_again_count"] * 2
                + entry["low_quiz_count"] * 3
                - entry["mastered_count"]
            )
            if entry["review_again_count"] > 0 or entry["low_quiz_count"] > 0:
                weak_areas.append({**entry, "priority": max(1, priority)})
        weak_areas.sort(key=lambda w: w["priority"], reverse=True)

        thumbs_up = sum(1 for f in fb_rows if int(f["rating"]) > 0)
        thumbs_down = sum(1 for f in fb_rows if int(f["rating"]) < 0)
        fb_confidences = [
            float(f["citation_confidence"])
            for f in fb_rows
            if f["citation_confidence"] is not None
        ]
        all_confidences = chat_confidences + fb_confidences
        avg_conf = (
            round(sum(all_confidences) / len(all_confidences), 3)
            if all_confidences
            else 0.0
        )

        total_eval = total_chats + len(fb_rows)
        grounded_total = grounded_chats + sum(1 for f in fb_rows if int(f["grounded"]) == 1)
        groundedness_rate = (
            round((grounded_total / total_eval) * 100.0, 1) if total_eval > 0 else 100.0
        )

        ragas_benchmark: Optional[dict[str, Any]] = None
        repo_ragas = (
            Path(__file__).resolve().parents[3]
            / "ml_finetuning"
            / "data"
            / "ragas_eval_summary.json"
        )
        for candidate in (self.db_path.parent / "ragas_eval_summary.json", repo_ragas):
            if candidate.exists():
                try:
                    loaded = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and "finetuned_model" in loaded:
                        ragas_benchmark = loaded
                        break
                except Exception:
                    pass

        return {
            "subjects": subjects,
            "streak_days": streak_days,
            "total_active_days": len(active_dates),
            "cards_mastered": cards_mastered,
            "cards_review_again": cards_review_again,
            "quizzes_scored": len(quiz_scores),
            "avg_quiz_score": (
                round(sum(quiz_scores) / len(quiz_scores), 1)
                if quiz_scores
                else None
            ),
            "weak_areas": weak_areas[:8],
            "evaluation": {
                "avg_citation_confidence": avg_conf,
                "groundedness_rate": groundedness_rate,
                "total_answers": total_eval,
                "thumbs_up": thumbs_up,
                "thumbs_down": thumbs_down,
                "feedback_total": thumbs_up + thumbs_down,
                "ragas_benchmark": ragas_benchmark,
            },
        }

    # ── Shares & Stats ────────────────────────────────────────────────────────

    def save_share(
        self,
        share_id: str,
        title: str,
        subject: Optional[str],
        messages: Sequence[dict[str, Any]],
        user_id: str = "default",
        expires_at: Optional[str] = None,
    ) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO shares (share_id, user_id, title, subject, messages_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (share_id, user_id, title, subject, json.dumps(list(messages)), created_at, expires_at),
            )
        return {
            "share_id": share_id,
            "title": title,
            "subject": subject,
            "messages": list(messages),
            "created_at": created_at,
            "expires_at": expires_at,
        }

    def purge_expired_shares(self, user_id: str) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM shares WHERE user_id = ? AND expires_at IS NOT NULL AND expires_at < ?",
                (user_id, now_iso),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def list_share_summaries(self, user_id: str) -> list[dict[str, Any]]:
        """Share metadata only (no message bodies) for list views."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT share_id, title, subject, created_at, expires_at FROM shares "
                "WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [
            {
                "share_id": str(r["share_id"]),
                "title": str(r["title"]),
                "subject": r["subject"],
                "created_at": str(r["created_at"]),
                "expires_at": str(r["expires_at"]) if r["expires_at"] else None,
            }
            for r in rows
        ]

    def count_shares(self, user_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM shares WHERE user_id = ?", (user_id,)
            ).fetchone()
        return int(row[0])

    def list_shares(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shares WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
            ).fetchall()
        return [self._row_to_share(r) for r in rows]

    def delete_share(self, share_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM shares WHERE share_id = ? AND user_id = ?", (share_id, user_id)
            )
            return bool(getattr(cur, "rowcount", 0))

    @staticmethod
    def _row_to_share(row: Any) -> dict[str, Any]:
        keys = row.keys() if hasattr(row, "keys") else []
        return {
            "share_id": str(row["share_id"]),
            "title": str(row["title"]),
            "subject": row["subject"],
            "messages": json.loads(row["messages_json"]),
            "created_at": str(row["created_at"]),
            "expires_at": (str(row["expires_at"]) if "expires_at" in keys and row["expires_at"] else None),
        }

    def get_share(self, share_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM shares WHERE share_id = ?",
                (share_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_share(row)

    def get_stats(self, user_id: Optional[str] = None) -> dict[str, int]:
        with self._connect() as conn:
            if user_id:
                docs_count = conn.execute(
                    "SELECT COUNT(*) FROM documents WHERE user_id = ?", (user_id,)
                ).fetchone()[0]
                parents_count = conn.execute(
                    "SELECT COUNT(*) FROM parent_chunks WHERE user_id = ?", (user_id,)
                ).fetchone()[0]
                children_count = conn.execute(
                    "SELECT COUNT(*) FROM child_chunks WHERE user_id = ?", (user_id,)
                ).fetchone()[0]
            else:
                docs_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                parents_count = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
                children_count = conn.execute("SELECT COUNT(*) FROM child_chunks").fetchone()[0]
        return {
            "documents_count": int(docs_count),
            "parent_chunks_count": int(parents_count),
            "child_chunks_count": int(children_count),
        }

    def update_document_storage_path(
        self,
        doc_id: str,
        storage_path: str,
        user_id: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            if user_id:
                conn.execute(
                    "UPDATE documents SET storage_path = ? WHERE doc_id = ? AND user_id = ?",
                    (storage_path, doc_id, user_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET storage_path = ? WHERE doc_id = ?",
                    (storage_path, doc_id),
                )

    def list_saved_citations(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_citations WHERE user_id = ? ORDER BY saved_at DESC",
                (user_id,),
            ).fetchall()
        return [
            {
                "id": str(r["citation_id"]),
                "doc_id": str(r["doc_id"]),
                "file_name": str(r["file_name"]),
                "subject": str(r["subject"]),
                "page_number": int(r["page_number"]),
                "page_numbers": json.loads(r["page_numbers"] or "[]"),
                "section_heading": str(r["section_heading"] or ""),
                "parent_id": str(r["parent_id"] or ""),
                "child_id": str(r["child_id"] or ""),
                "source_id": int(r["source_id"] or 1),
                "rerank_score": float(r["rerank_score"] or 0.0),
                "snippet": str(r["snippet"] or ""),
                "query": str(r["query"] or ""),
                "saved_at": str(r["saved_at"]),
            }
            for r in rows
        ]

    def upsert_saved_citation(
        self,
        *,
        user_id: str,
        citation_id: str,
        doc_id: str,
        file_name: str,
        subject: str,
        page_number: int,
        page_numbers: Sequence[int] = (),
        section_heading: str = "",
        parent_id: str = "",
        child_id: str = "",
        source_id: int = 1,
        rerank_score: float = 0.0,
        snippet: str = "",
        query: str = "",
        saved_at: Optional[str] = None,
    ) -> dict[str, Any]:
        ts = saved_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO saved_citations (
                    citation_id, user_id, doc_id, file_name, subject, page_number,
                    page_numbers, section_heading, parent_id, child_id, source_id,
                    rerank_score, snippet, query, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    citation_id,
                    user_id,
                    doc_id,
                    file_name,
                    subject,
                    int(page_number),
                    json.dumps(list(page_numbers) or [int(page_number)]),
                    section_heading,
                    parent_id,
                    child_id,
                    int(source_id),
                    float(rerank_score),
                    snippet,
                    query,
                    ts,
                ),
            )
        return {
            "id": citation_id,
            "doc_id": doc_id,
            "file_name": file_name,
            "subject": subject,
            "page_number": int(page_number),
            "page_numbers": list(page_numbers) or [int(page_number)],
            "section_heading": section_heading,
            "parent_id": parent_id,
            "child_id": child_id,
            "source_id": int(source_id),
            "rerank_score": float(rerank_score),
            "snippet": snippet,
            "query": query,
            "saved_at": ts,
        }

    def delete_saved_citation(self, citation_id: str, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM saved_citations WHERE citation_id = ? AND user_id = ?",
                (citation_id, user_id),
            )
            return int(cur.rowcount)

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        keys = row.keys()
        return DocumentRecord(
            doc_id=row["doc_id"],
            file_name=row["file_name"],
            subject=row["subject"],
            file_path=row["file_path"],
            page_count=row["page_count"],
            scanned_pages=json.loads(row["scanned_pages"]),
            ocr_pages=json.loads(row["ocr_pages"]),
            warnings=json.loads(row["warnings"]),
            created_at=row["created_at"],
            user_id=str(row["user_id"]) if "user_id" in keys else "default",
            ready_for_chat=bool(row["ready_for_chat"]) if "ready_for_chat" in keys else True,
            indexed_vectors=bool(row["indexed_vectors"]) if "indexed_vectors" in keys else True,
            status=str(row["status"]) if "status" in keys and row["status"] else "ready_bm25",
            storage_path=str(row["storage_path"]) if "storage_path" in keys and row["storage_path"] else "",
        )

    @staticmethod
    def _row_to_parent(row: sqlite3.Row) -> ParentChunkRecord:
        return ParentChunkRecord(
            parent_id=row["parent_id"],
            doc_id=row["doc_id"],
            subject=row["subject"],
            file_name=row["file_name"],
            page_number=row["page_number"],
            page_numbers=json.loads(row["page_numbers"]),
            heading=row["heading"],
            content=row["content"],
            token_count=row["token_count"],
            user_id=str(row["user_id"]) if "user_id" in row.keys() else "default",
        )

    @staticmethod
    def _row_to_child(row: sqlite3.Row) -> ChildChunkRecord:
        return ChildChunkRecord(
            child_id=row["child_id"],
            parent_id=row["parent_id"],
            doc_id=row["doc_id"],
            subject=row["subject"],
            file_name=row["file_name"],
            page_number=row["page_number"],
            page_numbers=json.loads(row["page_numbers"]),
            heading=row["heading"],
            content=row["content"],
            token_count=row["token_count"],
            user_id=str(row["user_id"]) if "user_id" in row.keys() else "default",
        )
