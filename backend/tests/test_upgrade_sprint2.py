from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agent.graph import NOT_FOUND_MESSAGE
from app.agent.llm_router import LLMRouter
from app.auth import SESSION_COOKIE_NAME, extract_display_name
from app.config import Settings
from app.main import create_app
from tests.test_agent_chat import (
    DeterministicHashEmbedder,
    KeywordOverlapScorer,
    _parse_sse_events,
)


def _make_auth_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "qdrant_path": tmp_path / "data" / "qdrant",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "pdf_storage_dir": tmp_path / "data" / "pdfs",
        "embedding_model": "test-deterministic",
        "enable_reranker": True,
        "enable_startup_warmup": False,
        "auth_required": True,
        "jwt_secret": "test-sprint2-jwt-secret-key-32bytes!",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_email_signup_login_logout_and_display_name(tmp_path: Path) -> None:
    assert extract_display_name("suraj@gmail.com") == "Suraj"
    assert extract_display_name("alice.smith@uni.edu") == "Alice Smith"

    app = create_app(
        settings=_make_auth_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )

    with TestClient(app) as client:
        # Unauthenticated protected requests must fail with 401
        assert client.get("/documents").status_code == 401
        assert client.get("/dashboard").status_code == 401
        assert client.get("/conversations").status_code == 401

        # Signup extracts display_name and sets httpOnly cookie + Bearer token
        signup_resp = client.post(
            "/auth/signup",
            json={
                "email": "suraj@gmail.com",
                "password": "password123",
                "remember_me": True,
            },
        )
        assert signup_resp.status_code == 200, signup_resp.text
        data = signup_resp.json()
        assert data["user"]["email"] == "suraj@gmail.com"
        assert data["user"]["display_name"] == "Suraj"
        assert data["access_token"]
        assert SESSION_COOKIE_NAME in signup_resp.cookies

        # Duplicate signup returns 409
        dup_resp = client.post(
            "/auth/signup",
            json={"email": "suraj@gmail.com", "password": "password123"},
        )
        assert dup_resp.status_code == 409

        # Cookie auth works on /auth/me
        me_cookie = client.get("/auth/me")
        assert me_cookie.status_code == 200
        assert me_cookie.json()["display_name"] == "Suraj"

        # Logout clears cookie
        client.post("/auth/logout")
        client.cookies.clear()
        assert client.get("/auth/me").status_code == 401

        # Invalid password fails with 401
        bad_login = client.post(
            "/auth/login",
            json={"email": "suraj@gmail.com", "password": "wrongpassword"},
        )
        assert bad_login.status_code == 401

        # Valid login returns Bearer token
        good_login = client.post(
            "/auth/login",
            json={
                "email": "suraj@gmail.com",
                "password": "password123",
                "remember_me": False,
            },
        )
        assert good_login.status_code == 200
        token = good_login.json()["access_token"]
        me_bearer = client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_bearer.status_code == 200
        assert me_bearer.json()["email"] == "suraj@gmail.com"


def test_strict_multi_user_isolation_documents_vectors_chats_dashboard(
    tmp_path: Path,
) -> None:
    async def fake_acompletion(**kwargs):
        user_msg = kwargs["messages"][-1]["content"]
        system_msg = kwargs["messages"][0]["content"]
        if "grade retrieval relevance" in system_msg.lower():
            return {
                "choices": [
                    {"message": {"content": '{"sufficient": true, "reason": "ok"}'}}
                ]
            }

        async def _stream():
            if "E - N + 2P" in user_msg:
                yield {
                    "choices": [
                        {
                            "delta": {
                                "content": "CyclomaticComplexityAlice measures control-flow paths [1]."
                            }
                        }
                    ]
                }
            else:
                yield {"choices": [{"delta": {"content": NOT_FOUND_MESSAGE}}]}

        return _stream()

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
    app = create_app(
        settings=_make_auth_settings(tmp_path, fast_full_doc_max_pages=0),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    alice_md = tmp_path / "alice_sepm.md"
    alice_md.write_text(
        "# Alice SEPM Notes\n\nCyclomaticComplexityAlice equals E - N + 2P in control-flow graphs.",
        encoding="utf-8",
    )
    bob_md = tmp_path / "bob_unix.md"
    bob_md.write_text(
        "# Bob UNIX Notes\n\nThe fork system call duplicates the calling process.",
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # Register User 1 (Alice) and User 2 (Bob)
        r1 = client.post(
            "/auth/signup",
            json={"email": "alice@gmail.com", "password": "alicepassword"},
        )
        assert r1.status_code == 200
        alice_headers = {"Authorization": f"Bearer {r1.json()['access_token']}"}
        client.cookies.clear()

        r2 = client.post(
            "/auth/signup",
            json={"email": "bob@gmail.com", "password": "bobpassword"},
        )
        assert r2.status_code == 200
        bob_headers = {"Authorization": f"Bearer {r2.json()['access_token']}"}
        client.cookies.clear()

        # Alice uploads her SEPM file
        with alice_md.open("rb") as fh:
            up_alice = client.post(
                "/upload",
                headers=alice_headers,
                data={"subject": "SEPM"},
                files={"file": ("alice_sepm.md", fh, "text/markdown")},
            )
        assert up_alice.status_code == 200, up_alice.text
        alice_doc_id = up_alice.json()["doc_id"]

        # Bob uploads his UNIX file
        with bob_md.open("rb") as fh:
            up_bob = client.post(
                "/upload",
                headers=bob_headers,
                data={"subject": "UNIX"},
                files={"file": ("bob_unix.md", fh, "text/markdown")},
            )
        assert up_bob.status_code == 200, up_bob.text
        bob_doc_id = up_bob.json()["doc_id"]

        # Alice chats and logs conversation + feedback + weak area
        with client.stream(
            "POST",
            "/chat",
            headers=alice_headers,
            json={
                "message": "What is CyclomaticComplexityAlice?",
                "subject": "SEPM",
                "conversation_id": "conv-alice-1",
            },
        ) as chat_alice:
            assert chat_alice.status_code == 200
            alice_events = _parse_sse_events(chat_alice.read().decode("utf-8"))
        alice_done = next(d for k, d in alice_events if k == "done")
        assert "CyclomaticComplexityAlice" in alice_done["answer"]

        fb = client.post(
            "/feedback",
            headers=alice_headers,
            json={
                "conversation_id": "conv-alice-1",
                "query": "What is CyclomaticComplexityAlice?",
                "retrieved_chunks": [{"doc_id": alice_doc_id, "page_number": 1}],
                "answer": alice_done["answer"],
                "rating": 1,
                "citation_confidence": 0.92,
                "grounded": True,
            },
        )
        assert fb.status_code == 200

        # ── Verify Bob CANNOT access ANY of Alice's data ──
        bob_docs = client.get("/documents", headers=bob_headers).json()
        assert [d["doc_id"] for d in bob_docs] == [bob_doc_id]

        bob_subjects = client.get("/subjects", headers=bob_headers).json()
        assert [s["subject"] for s in bob_subjects] == ["UNIX"]

        # Vector + BM25 search scoped to Bob never returns Alice's document or SEPM hits
        bob_search_sepm = client.post(
            "/search-test",
            headers=bob_headers,
            json={"query": "CyclomaticComplexityAlice control-flow", "subject": "SEPM"},
        )
        assert bob_search_sepm.status_code == 200
        assert bob_search_sepm.json()["total_results"] == 0

        bob_search_all = client.post(
            "/search-test",
            headers=bob_headers,
            json={"query": "CyclomaticComplexityAlice control-flow"},
        )
        assert bob_search_all.status_code == 200
        assert all(
            r["doc_id"] != alice_doc_id for r in bob_search_all.json()["results"]
        )

        # Direct doc_id endpoints block Bob with 404
        assert client.get(f"/pdf/{alice_doc_id}", headers=bob_headers).status_code == 404
        assert (
            client.get(f"/documents/{alice_doc_id}/pages", headers=bob_headers).status_code
            == 404
        )
        assert (
            client.delete(f"/documents/{alice_doc_id}", headers=bob_headers).status_code
            == 404
        )

        # Alice's document still intact
        assert client.get(f"/pdf/{alice_doc_id}", headers=alice_headers).status_code == 200

        # Bob cannot see or read Alice's conversations
        assert client.get("/conversations", headers=bob_headers).json() == []
        assert (
            client.get("/conversations/conv-alice-1", headers=bob_headers).status_code
            == 404
        )
        assert (
            client.delete("/conversations/conv-alice-1", headers=bob_headers).status_code
            == 404
        )

        # Bob's chat cannot retrieve Alice's PDF content
        with client.stream(
            "POST",
            "/chat",
            headers=bob_headers,
            json={"message": "What is CyclomaticComplexityAlice?"},
        ) as chat_bob:
            bob_events = _parse_sse_events(chat_bob.read().decode("utf-8"))
        bob_done = next(d for k, d in bob_events if k == "done")
        assert bob_done["answer"] == NOT_FOUND_MESSAGE

        # Bob's dashboard has zero Alice subjects or feedback
        bob_dash = client.get("/dashboard", headers=bob_headers).json()
        assert bob_dash["user"]["display_name"] == "Bob"
        assert [s["subject"] for s in bob_dash["subjects"]] == ["UNIX"]
        assert bob_dash["evaluation"]["feedback_total"] == 0


def test_dashboard_streak_weak_areas_and_feedback_dataset(tmp_path: Path) -> None:
    app = create_app(
        settings=_make_auth_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
    )
    with TestClient(app) as client:
        reg = client.post(
            "/auth/signup",
            json={"email": "student@college.edu", "password": "password123"},
        )
        assert reg.status_code == 200
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        client.cookies.clear()

        # Log flashcard ratings & low quiz score
        assert (
            client.post(
                "/study-activity",
                headers=headers,
                json={
                    "activity_type": "flashcard_review_again",
                    "subject": "UNIX",
                    "topic": "Deadlocks & Coffman Conditions",
                },
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/study-activity",
                headers=headers,
                json={
                    "activity_type": "flashcard_got_it",
                    "subject": "UNIX",
                    "topic": "Process Fork",
                },
            ).status_code
            == 200
        )
        # Quiz activity can no longer be posted by clients (it is recorded server-side when
        # a quiz is graded), so seed it directly through the store.
        assert (
            client.post(
                "/study-activity",
                headers=headers,
                json={"activity_type": "quiz", "subject": "TOC", "score": 55.0},
            ).status_code
            == 400
        )
        client.app.state.store.log_study_activity(
            user_id=reg.json()["user"]["user_id"],
            activity_type="quiz",
            subject="TOC",
            topic="Pumping Lemma",
            score=55.0,
        )

        # Log thumbs up & thumbs down feedback for fine-tuning dataset
        assert (
            client.post(
                "/feedback",
                headers=headers,
                json={
                    "query": "Explain fork()",
                    "retrieved_chunks": [{"doc_id": "d1", "page_number": 2}],
                    "answer": "fork() creates a child process [1].",
                    "rating": 1,
                    "citation_confidence": 0.9,
                    "grounded": True,
                },
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/feedback",
                headers=headers,
                json={
                    "query": "Explain Pumping Lemma",
                    "retrieved_chunks": [{"doc_id": "d2", "page_number": 5}],
                    "answer": "Incomplete answer.",
                    "rating": -1,
                    "citation_confidence": 0.6,
                    "grounded": True,
                },
            ).status_code
            == 200
        )

        dash = client.get("/dashboard", headers=headers).json()
        assert dash["streak_days"] >= 1
        assert dash["total_active_days"] >= 1
        assert dash["cards_mastered"] == 1
        assert dash["cards_review_again"] == 1
        assert dash["quizzes_scored"] == 1
        assert dash["avg_quiz_score"] == 55.0
        weak_topics = {w["topic"] for w in dash["weak_areas"]}
        assert "Deadlocks & Coffman Conditions" in weak_topics
        assert "Pumping Lemma" in weak_topics
        assert dash["evaluation"]["thumbs_up"] == 1
        assert dash["evaluation"]["thumbs_down"] == 1
        assert dash["evaluation"]["feedback_total"] == 2
        assert dash["evaluation"]["avg_citation_confidence"] == 0.75

        fb_rows = client.get("/feedback", headers=headers).json()
        assert len(fb_rows) == 2
        assert {r["rating"] for r in fb_rows} == {1, -1}


def test_rate_limiting_returns_clean_429_json(tmp_path: Path) -> None:
    app = create_app(
        settings=_make_auth_settings(tmp_path, rate_limit_auth="2/minute"),
        embedder=DeterministicHashEmbedder(),
    )
    with TestClient(app) as client:
        for _ in range(2):
            resp = client.post(
                "/auth/login",
                json={"email": "nobody@gmail.com", "password": "password123"},
            )
            assert resp.status_code == 401
        limited = client.post(
            "/auth/login",
            json={"email": "nobody@gmail.com", "password": "password123"},
        )
        assert limited.status_code == 429
        assert "detail" in limited.json()
