from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from fastapi.testclient import TestClient
from pptx import Presentation

from app.agent.llm_router import LLMRouter
from app.config import Settings
from app.main import create_app
from tests.test_agent_chat import DeterministicHashEmbedder, _parse_sse_events


def test_55_slide_pptx_character_fast_path_and_two_stage_upload(tmp_path: Path) -> None:
    """
    Uploading a 55-slide PPTX (page_count=55 > 20, total_chars <= 55,000) with two_stage=true
    must return ready_for_chat=True immediately before slow Stage 2 embeddings finish,
    and /chat must hit full_doc_loader -> grounded_synthesizer in 1 fast LLM call.
    """
    prs = Presentation()
    for idx in range(1, 56):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = f"Slide {idx}: Distributed Systems"
        if idx == 42:
            slide.placeholders[1].text = (
                "Raft consensus elects a single leader using randomized election timeouts and term counters."
            )
        else:
            slide.placeholders[1].text = (
                f"Architecture overview note number {idx} covering replication and fault tolerance."
            )
    pptx_path = tmp_path / "distributed_55_slides.pptx"
    prs.save(str(pptx_path))

    class SlowEmbedder(DeterministicHashEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            time.sleep(0.8)
            return super().embed_documents(texts)

    llm_calls: list[str] = []

    async def fake_acompletion(**kwargs: Any):
        llm_calls.append(kwargs["messages"][0]["content"])

        async def _stream():
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": "Raft consensus elects a leader with randomized timeouts [42]."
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
        embedding_model="BAAI/bge-small-en-v1.5",
        enable_reranker=False,
        auth_required=False,
    )
    assert settings.enable_reranker is False
    assert settings.fast_full_doc_max_chars == 20000

    app = create_app(
        settings=settings,
        embedder=SlowEmbedder(),
        llm_router=router,
    )

    with TestClient(app) as client:
        t0 = time.monotonic()
        with pptx_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "SEPM", "two_stage": "true"},
                files={
                    "file": (
                        "distributed_55_slides.pptx",
                        fh,
                        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    )
                },
            )
        elapsed_stage1 = time.monotonic() - t0
        assert up.status_code == 200, up.text
        up_data = up.json()
        assert up_data["page_count"] == 55
        assert up_data["ready_for_chat"] is True
        assert up_data["indexed_vectors"] is False
        assert elapsed_stage1 < 2.0

        # Query immediately via /chat -> must hit full_doc_loader because total_chars <= 55,000
        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "How does Raft consensus elect a leader?",
                "subject": "SEPM",
            },
        ) as chat_resp:
            assert chat_resp.status_code == 200
            events = _parse_sse_events(chat_resp.read().decode("utf-8"))

        trace_nodes = [d["node"] for kind, d in events if kind == "trace"]
        assert trace_nodes == ["subject_router", "full_doc_loader", "grounded_synthesizer"]
        assert len(llm_calls) == 1
        done_payload = next(d for kind, d in events if kind == "done")
        assert "Raft consensus" in done_payload["answer"]


def test_retrieval_timeout_falls_back_to_bm25_and_fast_groq_rerank(tmp_path: Path) -> None:
    """
    When corpus exceeds 55,000 chars (fast path disabled via max_pages=0),
    blocking vector search hits strict retrieval_timeout_s -> instant BM25 fallback,
    and enable_reranker=False + Groq fast_model reranks cleanly without CPU ONNX.
    """
    doc_path = tmp_path / "textbook.txt"
    doc_path.write_text(
        "Byzantine Fault Tolerance (BFT) requires 3f + 1 replicas to tolerate f arbitrary failures.",
        encoding="utf-8",
    )

    class BlockingQueryEmbedder(DeterministicHashEmbedder):
        def embed_query(self, text: str) -> list[float]:
            time.sleep(0.6)
            return super().embed_query(text)

    rerank_called = {"used": False}

    async def fake_acompletion(**kwargs: Any):
        sys_msg = kwargs["messages"][0]["content"].lower()
        if "grade retrieval relevance" in sys_msg:
            return {"choices": [{"message": {"content": '{"sufficient": true, "reason": "ok"}'}}]}
        if "rank candidate passages" in sys_msg:
            rerank_called["used"] = True
            return {"choices": [{"message": {"content": "[0]"}}]}

        async def _stream():
            yield {"choices": [{"delta": {"content": "BFT requires 3f + 1 replicas [1]."}}]}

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
        enable_reranker=False,
        enable_llm_rerank=True,
        fast_full_doc_max_pages=0,
        retrieval_timeout_s=0.15,
        auth_required=False,
    )
    app = create_app(
        settings=settings,
        embedder=BlockingQueryEmbedder(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with doc_path.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "DS"},
                files={"file": ("textbook.txt", fh, "text/plain")},
            )
        assert up.status_code == 200

        with client.stream(
            "POST",
            "/chat",
            json={"message": "How many replicas does Byzantine Fault Tolerance need?", "subject": "DS"},
        ) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events(resp.read().decode("utf-8"))

        done_payload = next(d for kind, d in events if kind == "done")
        assert "3f + 1" in done_payload["answer"]
        citations = next(d for kind, d in events if kind == "citations")["citations"]
        assert len(citations) >= 1
