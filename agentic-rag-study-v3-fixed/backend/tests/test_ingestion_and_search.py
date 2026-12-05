from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Sequence

import fitz
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion.parser import PDFParser
from app.main import create_app


class DeterministicHashEmbedder:
    """
    Lightweight deterministic embedder for offline pytest verification.

    Uses signed feature hashing over word/character n-grams so semantically
    matching queries produce high cosine similarity in Qdrant without downloading
    multi-gigabyte model weights during unit tests.
    """

    model_name = "test-deterministic-hash-128"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def _build_sample_pdf(output_path: Path) -> Path:
    """Create a 4-page sample PDF with distinct page topics plus an image-only scanned page."""
    doc = fitz.open()

    # Page 1: Classical Mechanics
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Classical Mechanics\n\n"
        "Newton's Second Law states that net force equals mass times acceleration (F = ma). "
        "In an inertial reference frame, momentum is conserved when no external impulse acts on the system.",
        fontsize=12,
    )

    # Page 2: Thermodynamics & Carnot Efficiency
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Thermodynamics and Entropy\n\n"
        "The Carnot cycle establishes the maximum theoretical efficiency of a heat engine operating "
        "between a hot reservoir Th and a cold reservoir Tc. Entropy of an isolated system never decreases.",
        fontsize=12,
    )

    # Page 3: Quantum Electrodynamics (multi-paragraph to verify chunking & page pinning)
    p3 = doc.new_page()
    p3.insert_text(
        (72, 72),
        "Quantum Tunneling\n\n"
        "Quantum tunneling allows a particle wavefunction to penetrate a potential barrier even when "
        "the particle's kinetic energy is lower than the barrier height. "
        "Alpha decay in heavy atomic nuclei and scanning tunneling microscopes rely directly on tunneling.\n\n"
        + ("Tunneling probability decays exponentially with barrier width and mass. " * 35),
        fontsize=11,
    )

    # Page 4: Embedded raster image simulating a scanned page with no selectable text
    p4 = doc.new_page()
    img_pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 80), False)
    img_pix.clear_with(240)
    p4.insert_image(fitz.Rect(72, 72, 272, 152), pixmap=img_pix)

    doc.save(str(output_path))
    doc.close()
    return output_path


def test_ingest_multipage_pdf_and_search_exact_page_metadata(tmp_path: Path) -> None:
    sample_pdf = _build_sample_pdf(tmp_path / "physics_notes.pdf")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        auth_required=False,
    )
    parser = PDFParser(
        ocr_fn=lambda _img_bytes: "Scanned Diagram Notes\n\nBragg diffraction peaks satisfy n lambda = 2 d sin theta."
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        parser=parser,
    )

    with TestClient(app) as client:
        with sample_pdf.open("rb") as fh:
            upload_resp = client.post(
                "/upload",
                data={"subject": "Physics"},
                files={"file": ("physics_notes.pdf", fh, "application/pdf")},
            )

        assert upload_resp.status_code == 200, upload_resp.text
        uploaded = upload_resp.json()
        doc_id = uploaded["doc_id"]

        assert uploaded["file_name"] == "physics_notes.pdf"
        assert uploaded["subject"] == "Physics"
        assert uploaded["page_count"] == 4
        assert uploaded["scanned_pages"] == [4]
        assert uploaded["ocr_pages"] == [4]
        assert uploaded["parent_chunks_count"] >= 4
        assert uploaded["child_chunks_count"] >= 4

        # Verify GET /documents
        docs_resp = client.get("/documents", params={"subject": "Physics"})
        assert docs_resp.status_code == 200
        docs = docs_resp.json()
        assert len(docs) == 1
        assert docs[0]["doc_id"] == doc_id
        assert docs[0]["file_name"] == "physics_notes.pdf"

        # Verify GET /documents returns empty for another subject
        other_docs = client.get("/documents", params={"subject": "History"})
        assert other_docs.status_code == 200
        assert other_docs.json() == []

        # Query fact from Page 2
        search_p2 = client.post(
            "/search-test",
            json={
                "query": "Carnot cycle maximum theoretical efficiency heat engine",
                "subject": "Physics",
                "top_k": 3,
            },
        )
        assert search_p2.status_code == 200
        p2_data = search_p2.json()
        assert p2_data["total_results"] >= 1
        top_p2 = p2_data["results"][0]
        assert top_p2["file_name"] == "physics_notes.pdf"
        assert top_p2["page_number"] == 2
        assert top_p2["subject"] == "Physics"
        assert top_p2["child_text"].startswith("[Physics | physics_notes.pdf | Page 2 |")
        assert "Carnot cycle" in top_p2["parent_text"]

        # Query fact from Page 3
        search_p3 = client.post(
            "/search-test",
            json={
                "query": "alpha decay scanning tunneling microscopes potential barrier",
                "subject": "Physics",
                "doc_id": doc_id,
                "top_k": 3,
            },
        )
        assert search_p3.status_code == 200
        top_p3 = search_p3.json()["results"][0]
        assert top_p3["file_name"] == "physics_notes.pdf"
        assert top_p3["page_number"] == 3
        assert top_p3["child_text"].startswith("[Physics | physics_notes.pdf | Page 3 |")

        # Query fact recovered via OCR on Page 4
        search_p4 = client.post(
            "/search-test",
            json={
                "query": "Bragg diffraction peaks lambda",
                "subject": "Physics",
                "top_k": 3,
            },
        )
        assert search_p4.status_code == 200
        top_p4 = search_p4.json()["results"][0]
        assert top_p4["file_name"] == "physics_notes.pdf"
        assert top_p4["page_number"] == 4

        # Verify subject filtering blocks unrelated subjects
        filtered_out = client.post(
            "/search-test",
            json={
                "query": "Carnot cycle heat engine",
                "subject": "Biology",
                "top_k": 3,
            },
        )
        assert filtered_out.status_code == 200
        assert filtered_out.json()["total_results"] == 0

        # Verify GET /pdf/{doc_id} serves original PDF
        pdf_resp = client.get(f"/pdf/{doc_id}")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert pdf_resp.content.startswith(b"%PDF-")

        # Verify unknown doc_id returns 404
        missing_pdf = client.get("/pdf/nonexistent-doc-id")
        assert missing_pdf.status_code == 404

        # Verify parent-child chunking invariants in SQLite
        children = app.state.store.list_child_chunks(doc_id=doc_id)
        assert len(children) == uploaded["child_chunks_count"]
        parent_ids = {c.parent_id for c in children}
        parents = app.state.store.get_parent_chunks_by_ids(list(parent_ids))
        assert len(parents) == uploaded["parent_chunks_count"]
        for child in children:
            assert child.token_count <= settings.child_chunk_tokens
            assert child.parent_id in parents
            assert child.page_number == parents[child.parent_id].page_number
            assert child.content.startswith(
                f"[{child.subject} | {child.file_name} | Page {child.page_number} |"
            )


def test_reject_pdf_over_250_pages_with_http_400(tmp_path: Path) -> None:
    big_pdf = tmp_path / "too_many_pages.pdf"
    doc = fitz.open()
    for _ in range(251):
        doc.new_page()
    doc.save(str(big_pdf))
    doc.close()

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
    )

    with TestClient(app) as client:
        with big_pdf.open("rb") as fh:
            resp = client.post(
                "/upload",
                data={"subject": "Textbook"},
                files={"file": ("too_many_pages.pdf", fh, "application/pdf")},
            )
        assert resp.status_code == 400
        assert (
            resp.json()["detail"]
            == "PDF has 251 pages. Maximum allowed is 250 pages per file."
        )
        assert client.get("/documents").json() == []


def test_qdrant_cloud_mode_and_local_default(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from app.db.sqlite_store import SQLiteStore
    from app.ingestion import indexer as indexer_mod

    default_cfg = Settings(_env_file=None, data_dir=tmp_path / "local_data")
    assert default_cfg.qdrant_mode == "local"
    default_cfg.ensure_directories()
    assert default_cfg.resolved_qdrant_path.exists()

    cloud_cfg = Settings(
        _env_file=None,
        data_dir=tmp_path / "cloud_data",
        qdrant_mode="cloud",
        qdrant_url="https://example.cloud.qdrant.io",
        qdrant_api_key="test-qdrant-key",
    )
    cloud_cfg.ensure_directories()
    assert not cloud_cfg.resolved_qdrant_path.exists()

    store = SQLiteStore(tmp_path / "meta.db")
    embedder = DeterministicHashEmbedder()

    with pytest.raises(ValueError, match="QDRANT_URL"):
        indexer_mod.HybridIndexer(
            sqlite_store=store,
            embedder=embedder,
            qdrant_mode="cloud",
            qdrant_url=None,
        )

    captured: dict = {}

    class DummyQdrantClient:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.payload_indexes: list[tuple[str, str]] = []

        def collection_exists(self, _name: str) -> bool:
            return False

        def create_collection(self, **_kwargs) -> None:
            return None

        def create_payload_index(self, *, collection_name: str, field_name: str, **_kwargs) -> None:
            self.payload_indexes.append((collection_name, field_name))

        def close(self) -> None:
            return None

    monkeypatch.setattr(indexer_mod, "QdrantClient", DummyQdrantClient)
    cloud_indexer = indexer_mod.HybridIndexer(
        sqlite_store=store,
        embedder=embedder,
        qdrant_mode="cloud",
        qdrant_url="https://example.cloud.qdrant.io",
        qdrant_api_key="test-qdrant-key",
    )
    assert captured == {
        "url": "https://example.cloud.qdrant.io",
        "api_key": "test-qdrant-key",
    }
    cloud_indexer._ensure_collection(128)
    assert cloud_indexer.client.payload_indexes == [
        ("rag_child_chunks", "doc_id"),
        ("rag_child_chunks", "subject"),
        ("rag_child_chunks", "user_id"),
    ]


def test_gemini_api_embedder_and_collection_recreation(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from app.db.sqlite_store import SQLiteStore
    from app.ingestion import indexer as indexer_mod

    recorded_calls: list[tuple[str, dict]] = []

    class DummyResponse:
        def __init__(self, count: int) -> None:
            self._count = count

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "embeddings": [
                    {"values": [float(i + 1) * 0.01] * 768}
                    for i in range(self._count)
                ]
            }

    class DummyHttpxClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def post(self, url: str, json: dict):
            recorded_calls.append((url, json))
            return DummyResponse(len(json["requests"]))

    monkeypatch.setattr(indexer_mod.httpx, "Client", DummyHttpxClient)

    # Requires GEMINI_API_KEY
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        indexer_mod.GeminiAPIEmbedder(api_key=None)

    provider_from_flag = indexer_mod.create_embedding_provider(
        embedding_model="BAAI/bge-m3",
        embedding_provider="gemini",
        gemini_api_key="test-gemini-key",
    )
    assert isinstance(provider_from_flag, indexer_mod.GeminiAPIEmbedder)
    assert provider_from_flag.model_name == "gemini-embedding-001"

    provider_from_model = indexer_mod.create_embedding_provider(
        embedding_model="gemini-embedding-001",
        embedding_provider="local",
        gemini_api_key="test-gemini-key",
    )
    assert isinstance(provider_from_model, indexer_mod.GeminiAPIEmbedder)

    # Batching > 100 documents splits cleanly into [100, 5] requests
    doc_vectors = provider_from_flag.embed_documents([f"chunk {i}" for i in range(105)])
    assert len(doc_vectors) == 105
    assert len(doc_vectors[0]) == 768
    assert [len(call[1]["requests"]) for call in recorded_calls] == [100, 5]
    assert recorded_calls[0][0] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-embedding-001:batchEmbedContents?key=test-gemini-key"
    )
    assert recorded_calls[0][1]["requests"][0]["outputDimensionality"] == 768
    assert recorded_calls[0][1]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"

    query_vec = provider_from_flag.embed_query("quantum tunneling")
    assert len(query_vec) == 768
    assert recorded_calls[-1][1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert recorded_calls[-1][1]["requests"][0]["outputDimensionality"] == 768

    # Startup warmup skips GeminiAPIEmbedder so boot makes zero embedding API calls
    calls_before_startup = len(recorded_calls)
    app = create_app(
        settings=Settings(
            _env_file=None,
            data_dir=tmp_path / "startup_data",
            qdrant_path=tmp_path / "startup_data" / "qdrant",
            sqlite_path=tmp_path / "startup_data" / "metadata.db",
            pdf_storage_dir=tmp_path / "startup_data" / "pdfs",
            embedding_provider="gemini",
            embedding_model="gemini-embedding-001",
            gemini_api_key="test-gemini-key",
            enable_reranker=False,
            enable_startup_warmup=True,
            auth_required=False,
        )
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert isinstance(app.state.indexer.embedder, indexer_mod.GeminiAPIEmbedder)
    assert len(recorded_calls) == calls_before_startup

    # Switching embedders with a different vector dimension recreates the Qdrant collection
    store = SQLiteStore(tmp_path / "recreate.db")
    idx_128 = indexer_mod.HybridIndexer(
        qdrant_path=tmp_path / "recreate_qdrant",
        sqlite_store=store,
        embedder=DeterministicHashEmbedder(dim=128),
    )
    idx_128._ensure_collection(128)
    assert idx_128.client.get_collection(idx_128.collection_name).config.params.vectors.size == 128
    idx_128.close()

    idx_768 = indexer_mod.HybridIndexer(
        qdrant_path=tmp_path / "recreate_qdrant",
        sqlite_store=store,
        embedder=provider_from_flag,
    )
    idx_768._ensure_collection(768)
    assert idx_768.client.get_collection(idx_768.collection_name).config.params.vectors.size == 768
    idx_768.close()
