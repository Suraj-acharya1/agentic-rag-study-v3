"""Regression tests for the security-hardening changes."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.main import create_app
from tests.test_agent_chat import DeterministicHashEmbedder, KeywordOverlapScorer


def _settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        enable_reranker=True,
        enable_startup_warmup=False,
        auth_required=True,
        jwt_secret="test-security-jwt-secret-key-32bytes!",
        allowed_origins="https://app.example.com",
        database_url=os.getenv("TEST_DATABASE_URL") or None,
    )
    base.update(overrides)
    return Settings(**base)


def _reset_postgres() -> None:
    url = os.getenv("TEST_DATABASE_URL")
    if url:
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


def _signup(client: TestClient, email: str = "a@example.com"):
    r = client.post("/auth/signup", json={"email": email, "password": "password123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_api_docs_are_disabled_by_default(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_api_docs_can_be_enabled_explicitly(tmp_path: Path) -> None:
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path, enable_api_docs=True),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )
    with TestClient(app) as c:
        assert c.get("/openapi.json").status_code == 200


def test_health_is_minimal_for_anonymous_and_detailed_when_signed_in(client: TestClient) -> None:
    anon = client.get("/health")
    assert anon.status_code == 200
    assert anon.json() == {"status": "ok"}
    h = _signup(client)
    full = client.get("/health", headers=h).json()
    assert full["status"] == "ok" and "documents_count" in full
    assert full["providers"]["jwt_secret_configured"] is True


def test_pdf_endpoint_only_allows_own_origins_to_frame(client: TestClient) -> None:
    h = _signup(client)
    up = client.post(
        "/upload", headers=h, data={"subject": "Bio"},
        files={"file": ("n.txt", b"Calvin cycle occurs in the stroma.", "text/plain")},
    )
    assert up.status_code == 200, up.text
    r = client.get(f"/pdf/{up.json()['doc_id']}", headers=h)
    csp = r.headers["content-security-policy"]
    assert "frame-ancestors 'self' https://app.example.com" in csp and "*" not in csp
    assert "x-frame-options" not in {k.lower() for k in r.headers}
    assert r.headers["x-content-type-options"] == "nosniff"


def test_upload_limits_are_enforced_while_streaming(tmp_path: Path) -> None:
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path, max_upload_mb=1),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )
    with TestClient(app) as c:
        h = _signup(c)
        big = c.post("/upload", headers=h, data={"subject": "Bio"},
                     files={"file": ("big.txt", b"a" * (2 * 1024 * 1024), "text/plain")})
        assert big.status_code == 413
        empty = c.post("/upload", headers=h, data={"subject": "Bio"},
                       files={"file": ("e.txt", b"", "text/plain")})
        assert empty.status_code == 400
        fake = c.post("/upload", headers=h, data={"subject": "Bio"},
                      files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
        assert fake.status_code == 400
        assert list((tmp_path / "data" / "pdfs").glob("*")) == []  # nothing left behind


def test_security_headers_and_no_store_on_auth(client: TestClient) -> None:
    r = client.post("/auth/login", json={"email": "x@example.com", "password": "password123"})
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["cache-control"] == "no-store"


def test_auth_cookie_is_secure_over_https_only(client: TestClient) -> None:
    body = {"email": "a@example.com", "password": "password123"}
    plain = client.post("/auth/signup", json=body)
    assert "secure" not in plain.headers["set-cookie"].lower()
    r = client.post(
        "/auth/login", json=body, headers={"X-Forwarded-Proto": "https"}
    )
    assert "secure" in r.headers["set-cookie"].lower()
    assert "httponly" in r.headers["set-cookie"].lower()


def test_unhandled_errors_do_not_leak_details(tmp_path: Path) -> None:
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )

    @app.get("/boom")
    async def boom():
        raise RuntimeError("db password is hunter2")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    assert "hunter2" not in r.text
    assert r.json()["detail"].startswith("Internal server error. Reference: ")


def test_module_logger_exists() -> None:
    # Error paths call `logger.warning(...)`; it was previously undefined (NameError).
    assert main_module.logger.name == "app.main"


def test_duplicate_upload_does_not_leave_a_second_file_on_disk(tmp_path: Path) -> None:
    _reset_postgres()
    app = create_app(
        settings=_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )
    with TestClient(app) as c:
        h = _signup(c)
        files = {"file": ("n.txt", b"The Calvin cycle occurs in the stroma.", "text/plain")}
        first = c.post("/upload", headers=h, data={"subject": "Bio"}, files=files)
        again = c.post("/upload", headers=h, data={"subject": "bio"}, files=files)
        assert first.status_code == again.status_code == 200
        assert again.json()["status"] == "duplicate"
        assert again.json()["doc_id"] == first.json()["doc_id"]
        assert len(list((tmp_path / "data" / "pdfs").glob("*"))) == 1
