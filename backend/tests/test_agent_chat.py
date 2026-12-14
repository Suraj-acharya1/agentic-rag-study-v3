from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import fitz
import pytest
from fastapi.testclient import TestClient

from app.agent.graph import NOT_FOUND_MESSAGE
from app.agent.llm_router import LLMRouter, LLMRouterError
from app.config import Settings
from app.db.sqlite_store import SQLiteStore
from app.ingestion.chunker import PagePinnedChunker
from app.ingestion.indexer import HybridSearchResult
from app.main import create_app
from app.retrieval.reranker import CrossEncoderReranker


class DeterministicHashEmbedder:
    """Offline deterministic embedder for fast Qdrant indexing in tests."""

    model_name = "test-deterministic-hash-128"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec


class KeywordOverlapScorer:
    """Deterministic cross-encoder scorer for offline reranking tests."""

    model_name = "test-keyword-reranker"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scores: list[float] = []
        for doc in documents:
            d_terms = set(re.findall(r"[a-z0-9]+", doc.lower()))
            overlap = len(q_terms & d_terms)
            scores.append(float(overlap) / max(1, len(q_terms)))
        return scores


def _build_biology_pdf(path: Path) -> Path:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Cellular Respiration\n\n"
        "Glycolysis occurs in the cytoplasm and breaks one glucose molecule into two pyruvate molecules.",
        fontsize=12,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Mitochondrial Electron Transport\n\n"
        "ATP synthase uses the proton gradient across the inner mitochondrial membrane to synthesize ATP "
        "during oxidative phosphorylation. Oxygen acts as the final electron acceptor.",
        fontsize=12,
    )
    doc.save(str(path))
    doc.close()
    return path


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw_block in body_text.strip().split("\n\n"):
        if not raw_block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in raw_block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class _FakeRateLimitError(Exception):
    status_code = 429


class _FakeNotFoundError(Exception):
    status_code = 404


def test_llm_router_modes_and_429_fallback() -> None:
    import asyncio

    calls: list[str] = []

    async def fake_acompletion(**kwargs):
        model = kwargs["model"]
        calls.append(model)
        if model == "groq/openai/gpt-oss-120b":
            raise _FakeNotFoundError("Model not found")
        if model.startswith("groq/"):
            raise _FakeRateLimitError("429 Too Many Requests")
        if model.startswith("gemini/"):
            raise ConnectionError("Gemini connection reset")
        return {"choices": [{"message": {"content": f"ok from {model}"}}]}

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        gemini_api_key="gem-test",
        ollama_host="http://localhost:11434",
        acompletion_fn=fake_acompletion,
    )

    res_auto = asyncio.run(
        router.acomplete([{"role": "user", "content": "hi"}], tier="smart", mode="auto")
    )
    assert res_auto.model == "ollama/qwen3:8b"
    assert calls == [
        "groq/openai/gpt-oss-120b",
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.5-flash-lite",
        "ollama/qwen3:8b",
    ]

    calls.clear()
    with pytest.raises(LLMRouterError):
        asyncio.run(
            router.acomplete([{"role": "user", "content": "hi"}], tier="fast", mode="cloud")
        )
    assert calls == [
        "groq/openai/gpt-oss-20b",
        "groq/meta-llama/llama-4-scout-17b-16e-instruct",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.8-flash",
    ]

    calls.clear()
    res_offline = asyncio.run(
        router.acomplete([{"role": "user", "content": "hi"}], tier="fast", mode="offline")
    )
    assert res_offline.model == "ollama/qwen3:8b"
    assert calls == ["ollama/qwen3:8b"]


def test_httpx_direct_streaming_and_http_fallback() -> None:
    import asyncio
    import httpx

    seen_urls: list[str] = []
    seen_max_tokens: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        seen_max_tokens.append(body["max_tokens"])

        if "api.groq.com" in str(request.url):
            return httpx.Response(429, json={"error": "rate_limit"})

        sse_body = (
            'data: {"choices":[{"delta":{"content":"Direct "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"httpx stream [1]."}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(
            200,
            content=sse_body,
            headers={"content-type": "text/event-stream"},
        )

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        gemini_api_key="gem-test",
        http_transport=httpx.MockTransport(handler),
    )

    async def _collect():
        tokens: list[str] = []
        models: list[str] = []
        async for chunk in router.astream(
            [{"role": "user", "content": "Explain fork"}],
            tier="smart",
            max_tokens=4096,
        ):
            tokens.append(chunk.token)
            models.append(chunk.model)
        return "".join(tokens), models

    text, models = asyncio.run(_collect())
    assert text == "Direct httpx stream [1]."
    assert models == ["gemini/gemini-3.8-flash", "gemini/gemini-3.8-flash"]
    assert seen_urls == [
        "https://api.groq.com/openai/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    ]
    assert seen_max_tokens == [4096, 4096, 4096]


def test_cross_encoder_reranker_hydrates_parent_and_respects_toggle(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "meta.db")
    store.save_document(
        doc_id="doc-1",
        file_name="bio.pdf",
        subject="Biology",
        file_path=str(tmp_path / "bio.pdf"),
        page_count=2,
    )
    chunker = PagePinnedChunker()
    from app.ingestion.parser import ParsedPage

    chunked = chunker.chunk_pages(
        doc_id="doc-1",
        pages=[
            ParsedPage(
                page_number=1,
                file_name="bio.pdf",
                subject="Biology",
                markdown_text="# Glycolysis\n\nPyruvate is produced in the cytoplasm.",
                headings=["Glycolysis"],
                primary_heading="Glycolysis",
            ),
            ParsedPage(
                page_number=2,
                file_name="bio.pdf",
                subject="Biology",
                markdown_text="# Oxidative Phosphorylation\n\nATP synthase produces ATP using proton gradients.",
                headings=["Oxidative Phosphorylation"],
                primary_heading="Oxidative Phosphorylation",
            ),
        ],
    )
    store.save_parent_chunks(chunked.parents)
    store.save_child_chunks(chunked.children)

    candidates = [
        HybridSearchResult(
            child_id=c.child_id,
            parent_id=c.parent_id,
            doc_id=c.doc_id,
            subject=c.subject,
            file_name=c.file_name,
            page_number=c.page_number,
            page_numbers=c.page_numbers,
            heading=c.heading,
            rrf_score=0.02 if c.page_number == 1 else 0.01,
            dense_score=0.5,
            bm25_score=1.0,
            dense_rank=1,
            bm25_rank=1,
            child_text=c.content,
            parent_text=c.content,
        )
        for c in chunked.children
    ]

    reranker = CrossEncoderReranker(
        sqlite_store=store,
        enable_reranker=True,
        scorer=KeywordOverlapScorer(),
    )
    ranked = reranker.rerank(
        query="ATP synthase proton gradient oxidative phosphorylation",
        candidates=candidates,
        top_k=5,
    )
    assert len(ranked) == 2
    assert ranked[0].page_number == 2
    assert ranked[0].file_name == "bio.pdf"
    assert ranked[0].section_heading == "Oxidative Phosphorylation"
    assert "ATP synthase" in ranked[0].parent_text

    bypass = CrossEncoderReranker(
        sqlite_store=store,
        enable_reranker=False,
        scorer=KeywordOverlapScorer(),
    )
    unreranked = bypass.rerank(
        query="ATP synthase proton gradient",
        candidates=candidates,
        top_k=5,
    )
    assert unreranked[0].page_number == 1


def test_chat_sse_streaming_and_citations_end_to_end(tmp_path: Path) -> None:
    pdf_path = _build_biology_pdf(tmp_path / "cell_biology.pdf")
    captured_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        messages = kwargs["messages"]
        user_msg = messages[-1]["content"]
        system_msg = messages[0]["content"]

        if "route questions" in system_msg:
            return {"choices": [{"message": {"content": '{"subject": "Biology"}'}}]}
        if "decompose questions" in system_msg:
            return {"choices": [{"message": {"content": '["ATP synthase proton gradient"]'}}]}
        if "grade retrieval relevance" in system_msg:
            return {
                "choices": [
                    {"message": {"content": '{"sufficient": true, "reason": "Direct match."}'}}
                ]
            }

        # Grounded synthesizer streaming response
        captured_prompts.append(user_msg)

        async def _stream():
            for piece in [
                "ATP synthase ",
                "uses the proton gradient ",
                "to synthesize ATP [1].",
            ]:
                yield {"choices": [{"delta": {"content": piece}}]}

        return _stream()

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        enable_reranker=True,
        llm_mode="auto",
        fast_full_doc_max_pages=0,
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "Biology"},
                files={"file": ("cell_biology.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        with client.stream(
            "POST",
            "/chat",
            json={"message": "How does ATP synthase produce ATP?", "subject": "Biology"},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = resp.read().decode("utf-8")

        events = _parse_sse_events(body)
        event_types = [e[0] for e in events]
        assert "trace" in event_types
        assert "token" in event_types
        assert "citations" in event_types
        assert event_types[-1] == "done"

        trace_nodes = [data["node"] for kind, data in events if kind == "trace"]
        assert trace_nodes == [
            "subject_router",
            "query_decomposer",
            "hybrid_retriever",
            "reranker",
            "crag_grader",
            "grounded_synthesizer",
        ]

        tokens = "".join(data["token"] for kind, data in events if kind == "token")
        assert "[1]" in tokens

        citations_payload = next(data for kind, data in events if kind == "citations")
        citations = citations_payload["citations"]
        assert len(citations) >= 1
        assert citations[0]["source_id"] == 1
        assert citations[0]["doc_id"] == doc_id
        assert citations[0]["file_name"] == "cell_biology.pdf"
        assert citations[0]["page_number"] == 2
        assert citations[0]["subject"] == "Biology"

        # Confirm XML <source> tags were provided to smart_model
        assert captured_prompts
        assert '<source id="1" file="cell_biology.pdf" page="2"' in captured_prompts[0]


def test_crag_retry_loop_and_not_found_fallback(tmp_path: Path) -> None:
    pdf_path = _build_biology_pdf(tmp_path / "cell_biology.pdf")
    grader_attempts = {"count": 0}
    force_not_found = {"enabled": False}

    async def fake_acompletion(**kwargs):
        system_msg = kwargs["messages"][0]["content"]
        if "decompose questions" in system_msg:
            return {"choices": [{"message": {"content": '["initial query"]'}}]}
        if "grade retrieval relevance" in system_msg:
            grader_attempts["count"] += 1
            if force_not_found["enabled"] or grader_attempts["count"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '{"sufficient": false, "reason": "Need broader terms."}'
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {"message": {"content": '{"sufficient": true, "reason": "Found on retry."}'}}
                ]
            }
        if "rewrite search queries" in system_msg:
            return {"choices": [{"message": {"content": '["pyruvate glycolysis"]'}}]}

        async def _stream():
            yield {"choices": [{"delta": {"content": "Glycolysis breaks glucose into pyruvate [1]."}}]}

        return _stream()

    router = LLMRouter(
        default_mode="offline",
        acompletion_fn=fake_acompletion,
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        llm_mode="offline",
        fast_full_doc_max_pages=0,
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "Biology"},
                files={"file": ("cell_biology.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 200

        # Case 1: Retries once via query_rewriter then succeeds
        with client.stream(
            "POST",
            "/chat",
            json={"message": "What happens in glycolysis?", "subject": "Biology"},
        ) as resp:
            events = _parse_sse_events(resp.read().decode("utf-8"))

        trace_nodes = [data["node"] for kind, data in events if kind == "trace"]
        assert "query_rewriter" in trace_nodes
        done_payload = next(data for kind, data in events if kind == "done")
        assert done_payload["retries"] == 1
        assert "[1]" in done_payload["answer"]

        # Case 2: Exhausts 2 retries and returns explicit Not Found message
        force_not_found["enabled"] = True
        with client.stream(
            "POST",
            "/chat",
            json={"message": "Explain dark matter halos", "subject": "Biology"},
        ) as resp:
            events_nf = _parse_sse_events(resp.read().decode("utf-8"))

        done_nf = next(data for kind, data in events_nf if kind == "done")
        citations_nf = next(data for kind, data in events_nf if kind == "citations")
        assert done_nf["retries"] == 2
        assert done_nf["answer"] == NOT_FOUND_MESSAGE
        assert citations_nf["citations"] == []


def test_health_and_delete_document_cleanup(tmp_path: Path) -> None:
    pdf_path = _build_biology_pdf(tmp_path / "cell_biology.pdf")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        enable_reranker=False,
        llm_mode="auto",
        groq_api_key="gsk-test",
        gemini_api_key=None,
        auth_required=False,
        enable_api_docs=True,  # this test inspects /openapi.json (disabled by default)
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
    )

    with TestClient(app) as client:
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "Biology"},
                files={"file": ("cell_biology.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        health = client.get("/health")
        assert health.status_code == 200
        cors_resp = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        openapi_schema = openapi_resp.json()
        for expected_path in (
            "/upload",
            "/documents",
            "/documents/{doc_id}",
            "/search-test",
            "/pdf/{doc_id}",
            "/chat",
            "/health",
        ):
            assert expected_path in openapi_schema["paths"]
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["documents_count"] == 1
        assert hdata["qdrant_ready"] is True
        assert hdata["enable_reranker"] is False
        assert hdata["providers"]["groq_configured"] is True
        assert hdata["providers"]["gemini_configured"] is False

        pdf_resp = client.get(f"/pdf/{doc_id}")
        assert pdf_resp.status_code == 200
        assert "frame-ancestors" in pdf_resp.headers.get("content-security-policy", "")

        # Verify PATCH /subjects/rename updates SQLite and Qdrant payload filtering
        rename_resp = client.patch(
            "/subjects/rename",
            json={"old_subject": "Biology", "new_subject": "CellBio"},
        )
        assert rename_resp.status_code == 200
        assert rename_resp.json()["updated_documents"] == 1
        assert len(client.get("/documents", params={"subject": "CellBio"}).json()) == 1
        assert client.get("/documents", params={"subject": "Biology"}).json() == []
        renamed_search = client.post(
            "/search-test",
            json={"query": "ATP synthase", "subject": "CellBio"},
        )
        assert renamed_search.status_code == 200
        assert renamed_search.json()["total_results"] >= 1
        assert renamed_search.json()["results"][0]["subject"] == "CellBio"

        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["doc_id"] == doc_id

        assert client.get("/documents").json() == []
        assert client.get(f"/pdf/{doc_id}").status_code == 404
        assert client.delete(f"/documents/{doc_id}").status_code == 404

        search_after = client.post(
            "/search-test",
            json={"query": "ATP synthase", "subject": "Biology"},
        )
        assert search_after.status_code == 200
        assert search_after.json()["total_results"] == 0


def test_fast_full_doc_path_for_small_pdfs_and_counting_queries(tmp_path: Path) -> None:
    pdf_path = tmp_path / "syllabus_exam.pdf"
    doc = fitz.open()
    for page_idx, body in enumerate(
        [
            "Module 1: Automata\n\nQ1. Define DFA. Q2. Convert NFA to DFA.",
            "Module 2: Context-Free Grammars\n\nQ3. Explain CNF. Q4. Define PDA.",
            "Module 3: Turing Machines\n\nQ5. Halting problem.",
        ],
        start=1,
    ):
        p = doc.new_page()
        p.insert_text((72, 72), body, fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    llm_calls: list[str] = []
    captured_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        llm_calls.append(kwargs["model"])
        captured_prompts.append(kwargs["messages"][-1]["content"])

        async def _stream():
            yield {"choices": [{"delta": {"content": "There are 5 questions across Modules 1-3 [1][3]."}}]}

        return _stream()

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        fast_full_doc_max_pages=15,
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "TOC"},
                files={"file": ("syllabus_exam.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 200

        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "How many questions are in Module 1 and Module 3?",
                "subject": "TOC",
            },
        ) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events(resp.read().decode("utf-8"))

        trace_nodes = [data["node"] for kind, data in events if kind == "trace"]
        assert trace_nodes == [
            "subject_router",
            "full_doc_loader",
            "grounded_synthesizer",
        ]
        # Exactly 1 smart LLM call (zero decomposer/grader/rewriter calls)
        assert len(llm_calls) == 1
        assert '<source id="1" file="syllabus_exam.pdf" page="1"' in captured_prompts[0]
        assert '<source id="2" file="syllabus_exam.pdf" page="2"' in captured_prompts[0]
        assert '<source id="3" file="syllabus_exam.pdf" page="3"' in captured_prompts[0]


def test_attached_docs_and_two_hop_cross_pdf_retrieval(tmp_path: Path) -> None:
    # PDF 1: Older syllabus PDF
    syllabus_pdf = tmp_path / "unix_syllabus.pdf"
    d1 = fitz.open()
    p1 = d1.new_page()
    p1.insert_text(
        (72, 72),
        "UNIX Syllabus\n\nModule 1: Process scheduling, fork system call, and pipe IPC.",
        fontsize=12,
    )
    d1.save(str(syllabus_pdf))
    d1.close()

    # PDF 2: Textbook / Notes PDF (multiple pages)
    notes_pdf = tmp_path / "unix_notes.pdf"
    d2 = fitz.open()
    n1 = d2.new_page()
    n1.insert_text(
        (72, 72),
        "Process Forking\n\nThe fork system call creates an exact child process returning 0 to the child.",
        fontsize=12,
    )
    n2 = d2.new_page()
    n2.insert_text(
        (72, 72),
        "Interprocess Pipes\n\nUnnamed pipes connect standard output of one process to standard input of another.",
        fontsize=12,
    )
    d2.save(str(notes_pdf))
    d2.close()

    # PDF 3: Attached Question Paper PDF
    qpaper_pdf = tmp_path / "unix_qpaper.pdf"
    d3 = fitz.open()
    q1 = d3.new_page()
    q1.insert_text(
        (72, 72),
        "UNIX Exam Paper\n\nQuestion 1: Explain how the fork system call creates a child process.\nQuestion 2: Explain pipe IPC.",
        fontsize=12,
    )
    d3.save(str(qpaper_pdf))
    d3.close()

    captured_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        system_msg = kwargs["messages"][0]["content"]
        user_msg = kwargs["messages"][-1]["content"]
        if "extract question text" in system_msg.lower():
            return {
                "choices": [
                    {"message": {"content": '["fork system call child process", "pipe IPC"]'}}
                ]
            }

        captured_prompts.append(user_msg)

        async def _stream():
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": "Question 1 asks about fork [1], which creates a child process [2].\n\n## Related Topics in Your PDFs\n- Pipe IPC [unix_notes.pdf · p. 2]"
                        }
                    }
                ]
            }

        return _stream()

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        fast_full_doc_max_pages=15,
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        for path in (syllabus_pdf, notes_pdf):
            with path.open("rb") as fh:
                r = client.post(
                    "/upload",
                    data={"subject": "UNIX"},
                    files={"file": (path.name, fh, "application/pdf")},
                )
                assert r.status_code == 200

        with qpaper_pdf.open("rb") as fh:
            qp = client.post(
                "/upload",
                data={"subject": "UNIX"},
                files={"file": ("unix_qpaper.pdf", fh, "application/pdf")},
            )
            assert qp.status_code == 200
            qp_id = qp.json()["doc_id"]

        # 1. Counting query scoped to attached_doc_ids prioritizes the attached PDF only
        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "How many questions are in this paper?",
                "subject": "UNIX",
                "attached_doc_ids": [qp_id],
            },
        ) as resp1:
            events1 = _parse_sse_events(resp1.read().decode("utf-8"))

        trace1 = [d["node"] for k, d in events1 if k == "trace"]
        assert trace1 == ["subject_router", "full_doc_loader", "grounded_synthesizer"]
        assert 'file="unix_qpaper.pdf"' in captured_prompts[0]
        assert 'file="unix_syllabus.pdf"' not in captured_prompts[0]

        # 2. Answering Question 1 triggers two_hop_retriever across ALL other UNIX PDFs
        captured_prompts.clear()
        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "Answer Question 1",
                "subject": "UNIX",
                "attached_doc_ids": [qp_id],
            },
        ) as resp2:
            events2 = _parse_sse_events(resp2.read().decode("utf-8"))

        trace2 = [d["node"] for k, d in events2 if k == "trace"]
        assert trace2 == ["subject_router", "two_hop_retriever", "grounded_synthesizer"]
        assert captured_prompts
        assert 'file="unix_qpaper.pdf"' in captured_prompts[0]
        assert 'file="unix_notes.pdf"' in captured_prompts[0]


def test_20_page_fast_path_and_simple_query_skips_decomposer(tmp_path: Path) -> None:
    pdf_18 = tmp_path / "eighteen_pages.pdf"
    doc = fitz.open()
    for i in range(1, 19):
        page = doc.new_page()
        page.insert_text((72, 72), f"Chapter {i}\n\nTopic {i} explanation.", fontsize=12)
    doc.save(str(pdf_18))
    doc.close()

    llm_system_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        llm_system_prompts.append(kwargs["messages"][0]["content"])
        if "decompose questions" in kwargs["messages"][0]["content"]:
            return {"choices": [{"message": {"content": '["Chapter 1", "Chapter 2"]'}}]}
        if "grade retrieval relevance" in kwargs["messages"][0]["content"]:
            return {"choices": [{"message": {"content": '{"sufficient": true, "reason": "ok"}'}}]}

        async def _stream():
            yield {"choices": [{"delta": {"content": "Summary from Chapter 1 [1]."}}]}

        return _stream()

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        sqlite_path=tmp_path / "data" / "metadata.db",
        pdf_storage_dir=tmp_path / "data" / "pdfs",
        embedding_model="test-deterministic",
        auth_required=False,
    )
    assert settings.fast_full_doc_max_pages == 20
    assert settings.fast_full_doc_max_chars == 20000
    assert settings.enable_reranker is False
    assert settings.reranker_candidate_k == 15
    assert settings.reranker_top_k == 8

    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with pdf_18.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "OS"},
                files={"file": ("eighteen_pages.pdf", fh, "application/pdf")},
            )
            assert up.status_code == 200

        with client.stream(
            "POST",
            "/chat",
            json={"message": "Explain Chapter 1", "subject": "OS"},
        ) as resp:
            events = _parse_sse_events(resp.read().decode("utf-8"))

        trace_nodes = [d["node"] for k, d in events if k == "trace"]
        assert trace_nodes == ["subject_router", "full_doc_loader", "grounded_synthesizer"]
        assert len(llm_system_prompts) == 1  # Only synthesizer called


def test_flashcards_and_topic_links_endpoint(tmp_path: Path) -> None:
    pdf_path = _build_biology_pdf(tmp_path / "cell_biology.pdf")

    async def fake_acompletion(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "cards": [
                                    {
                                        "front": "Where does glycolysis take place?",
                                        "back": "In the cytoplasm, converting glucose into two pyruvate molecules.",
                                        "source_id": 1,
                                        "difficulty": "Easy",
                                    },
                                    {
                                        "front": "What drives ATP synthase in mitochondria?",
                                        "back": "The proton gradient across the inner mitochondrial membrane.",
                                        "source_id": 2,
                                        "difficulty": "Medium",
                                    },
                                ],
                                "topic_links": [
                                    {
                                        "from_topic": "Glycolysis",
                                        "from_source_id": 1,
                                        "relation": "prerequisite for",
                                        "to_topic": "Oxidative Phosphorylation",
                                        "to_source_id": 2,
                                        "explanation": "Pyruvate from glycolysis feeds downstream mitochondrial ATP synthesis.",
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }

    router = LLMRouter(
        default_mode="auto",
        groq_api_key="gsk-test",
        acompletion_fn=fake_acompletion,
    )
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
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "Biology"},
                files={"file": ("cell_biology.pdf", fh, "application/pdf")},
            )
            assert up.status_code == 200
            doc_id = up.json()["doc_id"]

        fc_resp = client.post(
            "/flashcards",
            json={
                "subject": "Biology",
                "doc_ids": [doc_id],
                "topic": "Cellular Respiration",
                "count": 2,
            },
        )
        assert fc_resp.status_code == 200, fc_resp.text
        data = fc_resp.json()
        assert len(data["cards"]) == 2
        assert data["cards"][0]["doc_id"] == doc_id
        assert data["cards"][0]["file_name"] == "cell_biology.pdf"
        assert data["cards"][0]["page_number"] == 1
        assert data["cards"][1]["page_number"] == 2
        assert data["cards"][1]["difficulty"] == "Medium"

        assert len(data["topic_links"]) == 1
        link = data["topic_links"][0]
        assert link["from_topic"] == "Glycolysis"
        assert link["from_page"] == 1
        assert link["to_topic"] == "Oxidative Phosphorylation"
        assert link["to_page"] == 2
        assert link["from_doc_id"] == doc_id
        assert link["to_doc_id"] == doc_id
