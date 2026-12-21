"""Regression tests for the QA-audit fixes (limits, idempotency, shares, dedupe, etc.)."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import ChatRequest, create_app
from tests.test_agent_chat import DeterministicHashEmbedder, KeywordOverlapScorer

NOTES = (
    b"Photosynthesis Notes\n\nThe Calvin cycle occurs in the stroma and uses ATP and NADPH.\n"
    b"Light reactions occur in the thylakoid membranes.\n"
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        enable_reranker=True,
        enable_startup_warmup=False,
        auth_required=True,
        jwt_secret="test-qa-fixes-jwt-secret-key-32bytes!",
        # Set TEST_DATABASE_URL=postgresql://... to run this suite against Postgres.
        database_url=os.getenv("TEST_DATABASE_URL") or None,
    )


def _reset_postgres() -> None:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        return
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")


@pytest.fixture()
def client(tmp_path: Path):
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )
    with TestClient(app) as c:
        yield c


def _signup(client: TestClient, email: str) -> dict[str, str]:
    r = client.post("/auth/signup", json={"email": email, "password": "password123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _upload(client: TestClient, headers: dict[str, str], subject: str = "Bio", **extra: Any):
    return client.post(
        "/upload",
        headers=headers,
        files={"file": ("notes.txt", NOTES, "text/plain")},
        data={"subject": subject, **extra},
    )


# ── #1 chat limits ──────────────────────────────────────────────────────────────
def test_chat_message_length_is_capped(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    r = client.post("/chat", headers=h, json={"message": "x" * 4001})
    assert r.status_code == 422


def test_chat_history_is_trimmed_not_rejected() -> None:
    hist = [{"role": "user", "content": f"m{i}"} for i in range(100)]
    req = ChatRequest(message="hi", history=hist)
    assert len(req.history) == 40
    assert req.history[-1].content == "m99"


# ── #2 study activity ───────────────────────────────────────────────────────────
def test_study_activity_rejects_forged_scores(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    bad = client.post("/study-activity", headers=h, json={"activity_type": "chat", "score": 999})
    assert bad.status_code == 422
    quiz = client.post("/study-activity", headers=h, json={"activity_type": "quiz", "score": 100})
    assert quiz.status_code == 400
    ok = client.post("/study-activity", headers=h, json={"activity_type": "chat", "score": 50})
    assert ok.status_code == 200


# ── #3 quiz grading is idempotent ───────────────────────────────────────────────
def test_quiz_grade_is_idempotent(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    uid = client.get("/auth/me", headers=h).json()["user_id"]
    store = client.app.state.store
    store.save_quiz_session(
        quiz_id="quiz-1",
        user_id=uid,
        subject="Bio",
        topic=None,
        questions=[
            {
                "id": "q-1", "question_type": "mcq", "question": "Where?", "topic": "Calvin",
                "marks": 1, "options": ["stroma", "thylakoid"], "correct_option": 0,
                "explanation": "stroma", "expected_answer": "stroma",
                "doc_id": "d", "file_name": "f", "page_number": 1,
            }
        ],
    )
    body = {"quiz_id": "quiz-1", "answers": [{"question_id": "q-1", "selected_option": 0}]}
    first = client.post("/quiz/grade", headers=h, json=body)
    second = client.post("/quiz/grade", headers=h, json=body)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    dash = client.get("/dashboard", headers=h).json()
    assert dash["quizzes_scored"] == 1  # replay did not add another scored quiz
    missing = client.post("/quiz/grade", headers=h, json={"quiz_id": "nope", "answers": []})
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Quiz session not found."


# ── #4 shares ───────────────────────────────────────────────────────────────────
def test_share_lifecycle(client: TestClient) -> None:
    owner = _signup(client, "owner@example.com")
    other = _signup(client, "other@example.com")
    msgs = [{"role": "user", "content": "hi"}]
    r = client.post("/shares", headers=owner, json={"title": "t", "messages": msgs})
    assert r.status_code == 200
    sid = r.json()["share_id"]
    assert len(sid) >= 20  # unguessable
    assert client.get(f"/shares/{sid}").status_code == 200  # public read still works
    assert [s["share_id"] for s in client.get("/shares", headers=owner).json()] == [sid]
    assert client.delete(f"/shares/{sid}", headers=other).status_code == 404  # not the owner
    assert client.delete(f"/shares/{sid}", headers=owner).status_code == 200
    assert client.get(f"/shares/{sid}").status_code == 404


def test_share_expiry_and_size_caps(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    big = [{"role": "user", "content": "a" * 300_000}]
    assert client.post("/shares", headers=h, json={"title": "big", "messages": big}).status_code == 413
    too_many = [{"role": "user", "content": "x"}] * 201
    assert client.post("/shares", headers=h, json={"title": "t", "messages": too_many}).status_code == 422

    r = client.post("/shares", headers=h, json={"title": "t", "messages": [], "expires_in_days": 1})
    sid = r.json()["share_id"]
    assert r.json()["expires_at"]
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    store = client.app.state.store
    with store._connect() as conn:
        conn.execute("UPDATE shares SET expires_at = ? WHERE share_id = ?", (past, sid))
    assert client.get(f"/shares/{sid}").status_code == 410


# ── #5 no account enumeration ───────────────────────────────────────────────────
def test_login_and_reset_do_not_reveal_accounts(client: TestClient) -> None:
    _signup(client, "real@example.com")
    unknown = client.post("/auth/login", json={"email": "ghost@example.com", "password": "password123"})
    wrong = client.post("/auth/login", json={"email": "real@example.com", "password": "not-the-password"})
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json()

    r_unknown = client.post("/auth/forgot-password", json={"email": "ghost@example.com"})
    r_real = client.post("/auth/forgot-password", json={"email": "real@example.com"})
    assert r_unknown.status_code == 200
    assert r_unknown.json()["message"] == r_real.json()["message"]


# ── #7 duplicate uploads / #8 subject case / #13 page header ────────────────────
def test_duplicate_upload_is_reused_and_subject_case_normalised(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    first = _upload(client, h, "Biology")
    assert first.status_code == 200, first.text
    again = _upload(client, h, "biology")  # same file, different case of the subject
    assert again.status_code == 200
    assert again.json()["status"] == "duplicate"
    assert again.json()["doc_id"] == first.json()["doc_id"]
    assert len(client.get("/documents", headers=h).json()) == 1

    # Same bytes in a different subject are intentionally allowed.
    other = _upload(client, h, "Chemistry")
    assert other.json()["status"] != "duplicate"

    # Deleting the document lets the same file be uploaded again.
    client.delete(f"/documents/{first.json()['doc_id']}", headers=h)
    assert _upload(client, h, "Biology").json()["status"] != "duplicate"


def test_subject_names_are_case_insensitive(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    client.post("/subjects", headers=h, json={"name": "QA Biology"})
    r = client.post("/subjects", headers=h, json={"name": "qa biology"})
    assert r.json()["subject"] == "QA Biology"
    assert [s["subject"] for s in client.get("/subjects", headers=h).json()] == ["QA Biology"]


def test_page_viewer_hides_internal_index_header(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    doc_id = _upload(client, h, "Biology").json()["doc_id"]
    pages = client.get(f"/documents/{doc_id}/pages", headers=h).json()["pages"]
    assert pages and not pages[0]["content"].startswith("[")
    assert "Calvin cycle" in pages[0]["content"]


# ── #11 BM25 cache ──────────────────────────────────────────────────────────────
def test_bm25_cache_reused_and_invalidated(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    uid = client.get("/auth/me", headers=h).json()["user_id"]
    indexer = client.app.state.indexer
    first_doc = _upload(client, h, "Biology").json()["doc_id"]

    indexer._bm25_search("calvin cycle", None, None, 5, user_id=uid)
    cached = dict(indexer._bm25_cache)
    assert len(cached) == 1
    indexer._bm25_search("stroma", None, None, 5, user_id=uid)
    assert list(indexer._bm25_cache.values())[0] is list(cached.values())[0]  # reused, not rebuilt

    client.delete(f"/documents/{first_doc}", headers=h)  # corpus changed -> rebuilt
    hits, lookup = indexer._bm25_search("calvin cycle", None, None, 5, user_id=uid)
    assert hits == [] and lookup == {}


# ── #10 min dense score ─────────────────────────────────────────────────────────
def test_min_dense_score_filters_weak_dense_only_hits(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    uid = client.get("/auth/me", headers=h).json()["user_id"]
    _upload(client, h, "Biology")
    indexer = client.app.state.indexer
    indexer.min_dense_score = 0.0
    baseline = indexer.search("zzzz qqqq unrelated", top_k=3, user_id=uid)
    indexer.min_dense_score = 1.01  # impossible threshold: every dense-only hit is dropped
    filtered = indexer.search("zzzz qqqq unrelated", top_k=3, user_id=uid)
    assert len(filtered) <= len(baseline)
    assert filtered == []


# ── #14-#17 low-priority fixes ──────────────────────────────────────────────────
def test_saved_citation_requires_own_document(client: TestClient) -> None:
    owner = _signup(client, "owner@example.com")
    other = _signup(client, "other@example.com")
    doc_id = _upload(client, owner, "Biology").json()["doc_id"]

    bogus = client.post("/citations", headers=owner, json={"doc_id": "x", "file_name": "f.txt"})
    assert bogus.status_code == 404
    foreign = client.post("/citations", headers=other, json={"doc_id": doc_id, "file_name": "f.txt"})
    assert foreign.status_code == 404  # cannot cite someone else's document

    ok = client.post(
        "/citations",
        headers=owner,
        json={"doc_id": doc_id, "file_name": "spoofed.pdf", "subject": "Spoofed", "snippet": "s" * 5000},
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["file_name"] == "notes.txt" and body["subject"] == "Biology"  # from the stored doc
    assert len(body["snippet"]) <= 2000


def test_flashcards_unknown_subject_is_404_and_free(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    r = client.post("/flashcards", headers=h, json={"subject": "Nope Subject", "count": 3})
    assert r.status_code == 404
    assert "Nope Subject" in r.json()["detail"]
    assert client.get("/quota", headers=h).json()["used_today"] == 0


def test_flashcards_with_no_cards_do_not_use_quota(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    client.post("/subjects", headers=h, json={"name": "Empty"})  # exists but has no documents
    r = client.post("/flashcards", headers=h, json={"subject": "empty", "count": 3})
    assert r.status_code == 200 and r.json()["cards"] == []
    assert client.get("/quota", headers=h).json()["used_today"] == 0


def test_refusal_detection_drops_citations() -> None:
    from app.agent.graph import _is_refusal

    assert _is_refusal("I\u2019m sorry, but I can\u2019t comply with that.")
    assert _is_refusal("I cannot help with that request.")
    assert not _is_refusal("The Calvin cycle occurs in the stroma [1].")
    assert not _is_refusal("I can't tell from the intro, but the stroma hosts it [1].")
    assert not _is_refusal("Sorry-style opening but long " + "x" * 300)


# ── review follow-ups ───────────────────────────────────────────────────────────
def test_long_history_items_are_truncated_not_rejected() -> None:
    long_answer = "x" * 20_000
    req = ChatRequest(message="next question", history=[{"role": "assistant", "content": long_answer}])
    assert len(req.history[0].content) == 8000  # shortened, so the follow-up still works


def _fake_request(headers: dict[str, str], peer: str = "10.0.0.1"):
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (peer, 1234),
    }
    return Request(scope)


def test_rate_limit_key_ignores_spoofable_forwarded_for(client: TestClient, monkeypatch) -> None:
    key = client.app.state.rate_limit_key
    monkeypatch.setenv("RENDER", "true")
    # X-Forwarded-For is client-controlled and must never decide the bucket.
    assert key(_fake_request({"X-Forwarded-For": "6.6.6.6, 1.1.1.1"})) == "10.0.0.1"
    # Cloudflare's header is trusted on Render.
    assert key(_fake_request({"CF-Connecting-IP": "203.0.113.9", "X-Forwarded-For": "6.6.6.6"})) == "203.0.113.9"
    monkeypatch.delenv("RENDER")
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert key(_fake_request({"CF-Connecting-IP": "203.0.113.9"})) == "10.0.0.1"  # not behind a trusted proxy


def test_forgot_password_reply_is_identical_and_mail_is_sent_in_background(tmp_path: Path, monkeypatch) -> None:
    import app.main as main_mod

    sent: list[str] = []

    async def fake_send(**kwargs):
        sent.append(kwargs["to_email"])
        return {"delivery": "resend"}

    monkeypatch.setattr(main_mod, "send_password_reset_email", fake_send)
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path).model_copy(update={"resend_api_key": "re_test"}),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )
    with TestClient(app) as c:
        _signup(c, "real@example.com")
        known = c.post("/auth/forgot-password", json={"email": "real@example.com"})
        unknown = c.post("/auth/forgot-password", json={"email": "ghost@example.com"})
    assert known.status_code == unknown.status_code == 200
    assert known.json() == unknown.json()  # no "delivery" or other hints
    assert sent == ["real@example.com"]


def test_identical_upload_in_flight_is_not_processed_twice(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    uid = client.get("/auth/me", headers=h).json()["user_id"]
    store = client.app.state.store
    # Simulate an upload that registered its hash but has not finished processing.
    import hashlib

    digest = hashlib.sha256(NOTES).hexdigest()
    store.register_upload_hash(user_id=uid, subject="Bio", content_hash=digest, doc_id="pending-doc")
    r = _upload(client, h, "bio")
    assert r.status_code == 409
    assert "already being uploaded" in r.json()["detail"]
    # Once that document is gone (failed/deleted) the hash is forgotten and uploads work again.
    store.delete_document("pending-doc", user_id=uid)
    assert _upload(client, h, "Bio").status_code == 200


def test_expired_shares_are_purged_and_list_is_lightweight(client: TestClient) -> None:
    h = _signup(client, "a@example.com")
    store = client.app.state.store
    sid = client.post("/shares", headers=h, json={"title": "old", "messages": [{"role": "user", "content": "hi"}], "expires_in_days": 1}).json()["share_id"]
    keep = client.post("/shares", headers=h, json={"title": "keep", "messages": [{"role": "user", "content": "hi"}]}).json()["share_id"]
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    with store._connect() as conn:
        conn.execute("UPDATE shares SET expires_at = ? WHERE share_id = ?", (past, sid))
    listed = client.get("/shares", headers=h).json()
    assert [s["share_id"] for s in listed] == [keep]  # expired one purged
    assert "messages" not in listed[0]  # summaries only, no message bodies
