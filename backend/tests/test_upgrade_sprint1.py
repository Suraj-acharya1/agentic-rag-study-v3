from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from PIL import Image
from pptx import Presentation

from app.agent.graph import NOT_FOUND_MESSAGE
from app.agent.llm_router import LLMRouter
from app.config import Settings
from app.ingestion import indexer as indexer_mod
from app.ingestion.parser import PDFParser
from app.main import create_app
from tests.test_agent_chat import (
    DeterministicHashEmbedder,
    KeywordOverlapScorer,
    _parse_sse_events,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "qdrant_path": tmp_path / "data" / "qdrant",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "pdf_storage_dir": tmp_path / "data" / "pdfs",
        "embedding_model": "test-deterministic",
        "enable_reranker": True,
        "enable_startup_warmup": False,
        "auth_required": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_contextualize_query_followup_memory_and_retrieval(tmp_path: Path) -> None:
    notes_md = tmp_path / "sepm_notes.md"
    notes_md.write_text(
        "# Agile Sprint Planning\n\n"
        "Sprint planning defines the sprint goal and selects backlog items for the upcoming iteration.\n\n"
        + ("Detailed agile planning guidelines and velocity tracking. " * 220)
        + "\n\n# Cyclomatic Complexity\n\n"
        "Cyclomatic complexity V(G) measures linearly independent paths through a program control flow graph.\n",
        encoding="utf-8",
    )

    seen_search_inputs: list[str] = []
    seen_synth_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        system_msg = kwargs["messages"][0]["content"]
        user_msg = kwargs["messages"][-1]["content"]

        if "contextualize follow-up" in system_msg.lower():
            assert "1. Explain Agile Sprint Planning" in user_msg
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "rewritten_query": (
                                        "Answer the framed questions from the notes: "
                                        "1. Explain Agile Sprint Planning. "
                                        "2. What is Cyclomatic Complexity?"
                                    ),
                                    "allow_external": False,
                                }
                            )
                        }
                    }
                ]
            }
        if "decompose questions" in system_msg.lower():
            seen_search_inputs.append(user_msg)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '["Agile Sprint Planning", "Cyclomatic Complexity"]'
                        }
                    }
                ]
            }
        if "grade retrieval relevance" in system_msg.lower():
            seen_search_inputs.append(user_msg)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"sufficient": true, "reason": "Both topics found."}'
                        }
                    }
                ]
            }

        seen_synth_prompts.append(user_msg)

        async def _stream():
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": (
                                "1. Sprint planning defines the sprint goal [1].\n"
                                "2. Cyclomatic complexity V(G) counts independent paths [2]."
                            )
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
    app = create_app(
        settings=_make_settings(tmp_path, fast_full_doc_max_pages=0),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with notes_md.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "SEPM"},
                files={"file": ("sepm_notes.md", fh, "text/markdown")},
            )
        assert up.status_code == 200, up.text

        history = [
            {"role": "user", "content": "Frame 2 exam questions from my SEPM notes."},
            {
                "role": "assistant",
                "content": (
                    "Here are 2 framed questions:\n"
                    "1. Explain Agile Sprint Planning.\n"
                    "2. What is Cyclomatic Complexity?"
                ),
            },
        ]

        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "Answer those framed questions",
                "history": history,
                "subject": "SEPM",
                "study_mode": "eli5",
            },
        ) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events(resp.read().decode("utf-8"))

        traces = [d for kind, d in events if kind == "trace"]
        assert traces[0]["node"] == "contextualize_query"
        assert traces[0]["contextualized"] is True
        assert "Agile Sprint Planning" in traces[0]["rewritten_query"]

        # Confirm rewritten self-contained query reached decomposition/retrieval
        assert any("Agile Sprint Planning" in text for text in seen_search_inputs)
        assert seen_synth_prompts
        assert "Recent Conversation Context:" in seen_synth_prompts[0]
        done_data = next(d for kind, d in events if kind == "done")
        assert "Sprint planning" in done_data["answer"]


def test_external_resources_and_non_strict_grounding_supplement(tmp_path: Path) -> None:
    txt_file = tmp_path / "agile.txt"
    txt_file.write_text(
        "Scrum Artifacts\n\nProduct backlog, sprint backlog, and increment are the core Scrum artifacts.",
        encoding="utf-8",
    )

    captured_system_prompts: list[str] = []

    async def fake_acompletion(**kwargs):
        system_msg = kwargs["messages"][0]["content"]
        captured_system_prompts.append(system_msg)
        if "grade retrieval relevance" in system_msg.lower():
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"sufficient": false, "reason": "No XP details in file."}'
                        }
                    }
                ]
            }
        if "rewrite search queries" in system_msg.lower():
            return {"choices": [{"message": {"content": '["Scrum Extreme Programming"]'}}]}

        async def _stream():
            yield {
                "choices": [
                    {
                        "delta": {
                            "content": (
                                "Scrum uses product and sprint backlogs [1].\n\n"
                                "## Supplemental Explanation (External Resources)\n"
                                "Extreme Programming emphasizes pair programming and TDD."
                            )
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
    app = create_app(
        settings=_make_settings(tmp_path, fast_full_doc_max_pages=0),
        embedder=DeterministicHashEmbedder(),
        reranker_scorer=KeywordOverlapScorer(),
        llm_router=router,
    )

    with TestClient(app) as client:
        with txt_file.open("rb") as fh:
            up = client.post(
                "/upload",
                data={"subject": "SEPM"},
                files={"file": ("agile.txt", fh, "text/plain")},
            )
        assert up.status_code == 200

        # Case 1: Strict grounding ON, but user asks to include external resources
        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "Compare Scrum artifacts with Extreme Programming and include external resources",
                "subject": "SEPM",
                "strict_grounding": True,
            },
        ) as resp1:
            events1 = _parse_sse_events(resp1.read().decode("utf-8"))

        done1 = next(d for kind, d in events1 if kind == "done")
        assert done1["answer"] != NOT_FOUND_MESSAGE
        assert "Supplemental Explanation" in done1["answer"]
        assert any("External/supplemental mode is active" in s for s in captured_system_prompts)

        # Case 2: Strict grounding OFF with unrelated query (zero passages / irrelevant)
        with client.stream(
            "POST",
            "/chat",
            json={
                "message": "Explain quantum error correction codes",
                "subject": "SEPM",
                "strict_grounding": False,
            },
        ) as resp2:
            events2 = _parse_sse_events(resp2.read().decode("utf-8"))

        done2 = next(d for kind, d in events2 if kind == "done")
        assert done2["answer"] != NOT_FOUND_MESSAGE


def test_multi_format_ingestion_pptx_docx_txt_md_image(tmp_path: Path) -> None:
    # 1. PPTX with 2 slides + speaker notes + table
    pptx_path = tmp_path / "architecture.pptx"
    prs = Presentation()
    slide1 = prs.slides.add_slide(prs.slide_layouts[1])
    slide1.shapes.title.text = "Microservices Intro"
    slide1.placeholders[1].text = "Services communicate over lightweight APIs."
    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Circuit Breaker Pattern"
    slide2.placeholders[1].text = "Prevents cascading failures across distributed nodes."
    slide2.notes_slide.notes_text_frame.text = "Remember Hystrix resilience timeouts."
    prs.save(str(pptx_path))

    # 2. DOCX with heading, paragraph, and table
    docx_path = tmp_path / "requirements.docx"
    docx = DocxDocument()
    docx.add_heading("Non-Functional Requirements", level=1)
    docx.add_paragraph("System availability target is 99.95 percent uptime.")
    tbl = docx.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Target"
    tbl.cell(1, 0).text = "Latency"
    tbl.cell(1, 1).text = "Under 200ms"
    docx.save(str(docx_path))

    # 3. TXT & MD
    txt_path = tmp_path / "glossary.txt"
    txt_path.write_text("Kanban limits work in progress using visual boards.", encoding="utf-8")
    md_path = tmp_path / "testing.md"
    md_path.write_text("# Mutation Testing\n\nEvaluates test suite quality by seeding small faults.", encoding="utf-8")

    # 4. PNG image
    img_path = tmp_path / "diagram.png"
    img = Image.new("RGB", (240, 120), color=(240, 244, 248))
    img.save(str(img_path))

    parser = PDFParser(
        ocr_fn=lambda _b: "# State Transition Diagram\n\nIdle transitions to Active on StartEvent."
    )
    app = create_app(
        settings=_make_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
        parser=parser,
    )

    with TestClient(app) as client:
        uploads = [
            ("architecture.pptx", pptx_path, "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
            ("requirements.docx", docx_path, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            ("glossary.txt", txt_path, "text/plain"),
            ("testing.md", md_path, "text/markdown"),
            ("diagram.png", img_path, "image/png"),
        ]
        doc_ids: dict[str, str] = {}
        for fname, fpath, mime in uploads:
            with fpath.open("rb") as fh:
                res = client.post(
                    "/upload",
                    data={"subject": "SEPM"},
                    files={"file": (fname, fh, mime)},
                )
            assert res.status_code == 200, f"{fname} failed: {res.text}"
            doc_ids[fname] = res.json()["doc_id"]

        # Verify unsupported extension rejected cleanly with 400
        bad = client.post(
            "/upload",
            data={"subject": "SEPM"},
            files={"file": ("malware.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
        )
        assert bad.status_code == 400

        # Verify per-subject counts
        subj_resp = client.get("/subjects")
        assert subj_resp.status_code == 200
        subj_list = subj_resp.json()
        assert len(subj_list) == 1
        assert subj_list[0]["subject"] == "SEPM"
        assert subj_list[0]["document_count"] == 5
        assert subj_list[0]["total_pages"] == 6

        # Verify PPTX slide 2 speaker notes search
        s_pptx = client.post(
            "/search-test",
            json={"query": "Hystrix resilience timeouts circuit breaker", "subject": "SEPM"},
        )
        assert s_pptx.status_code == 200
        assert s_pptx.json()["results"][0]["file_name"] == "architecture.pptx"
        assert s_pptx.json()["results"][0]["page_number"] == 2

        # Verify Image OCR search
        s_img = client.post(
            "/search-test",
            json={"query": "State Transition Diagram StartEvent", "subject": "SEPM"},
        )
        assert s_img.status_code == 200
        assert s_img.json()["results"][0]["file_name"] == "diagram.png"

        # Verify /documents/{doc_id}/pages returns extracted content
        pages_resp = client.get(f"/documents/{doc_ids['architecture.pptx']}/pages")
        assert pages_resp.status_code == 200
        assert pages_resp.json()["page_count"] == 2
        assert "Circuit Breaker" in pages_resp.json()["pages"][1]["content"]


def test_async_background_upload_queue_status_and_shares(tmp_path: Path) -> None:
    md_path = tmp_path / "async_notes.md"
    md_path.write_text("# Async Queue\n\nBackground ingestion keeps the UI snappy.", encoding="utf-8")

    app = create_app(
        settings=_make_settings(tmp_path),
        embedder=DeterministicHashEmbedder(),
    )

    with TestClient(app) as client:
        with md_path.open("rb") as fh:
            accepted = client.post(
                "/upload",
                data={"subject": "OS", "background": "true"},
                files={"file": ("async_notes.md", fh, "text/markdown")},
            )
        assert accepted.status_code == 202, accepted.text
        job = accepted.json()
        job_id = job["job_id"]
        assert job["status"] == "queued"

        # Poll status until completed
        final_status = None
        for _ in range(40):
            st = client.get(f"/upload/status/{job_id}")
            assert st.status_code == 200
            final_status = st.json()
            if final_status["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "completed"
        assert final_status["result"]["subject"] == "OS"
        assert len(client.get("/documents", params={"subject": "OS"}).json()) == 1

        # Also check SSE events endpoint returns completed event
        with client.stream("GET", f"/upload/events/{job_id}") as ev_resp:
            assert ev_resp.status_code == 200
            events = _parse_sse_events(ev_resp.read().decode("utf-8"))
        assert any(kind == "completed" for kind, _ in events)

        # Share create & fetch
        share_create = client.post(
            "/shares",
            json={
                "title": "OS Study Thread",
                "subject": "OS",
                "messages": [{"role": "user", "content": "Explain async queue"}],
            },
        )
        assert share_create.status_code == 200
        share_id = share_create.json()["share_id"]
        fetched = client.get(f"/shares/{share_id}")
        assert fetched.status_code == 200
        assert fetched.json()["title"] == "OS Study Thread"
        assert client.get("/shares/does-not-exist").status_code == 404


def test_gemini_embedder_429_retry_and_key_sanitization(tmp_path: Path, monkeypatch) -> None:
    secret_key = "AIzaSySecretTestKeyDoNotLeak1234567890"
    attempts = {"count": 0}

    class RetryMockClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def post(self, _url: str, json: dict):
            attempts["count"] += 1
            if attempts["count"] <= 2:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "0"},
                    json={"error": {"message": "Rate limit exceeded"}},
                )
            reqs = json["requests"]
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1] * 768} for _ in reqs]},
            )

    monkeypatch.setattr(indexer_mod.httpx, "Client", RetryMockClient)

    embedder = indexer_mod.GeminiAPIEmbedder(
        api_key=secret_key,
        max_retries=3,
        base_backoff_seconds=0.01,
        batch_delay_seconds=0.0,
    )
    vectors = embedder.embed_documents(["hello world", "second chunk"])
    assert len(vectors) == 2
    assert attempts["count"] == 3

    # Now simulate permanent failure where httpx includes ?key=... in exception text
    class FailingClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def post(self, url: str, json: dict):
            req = httpx.Request("POST", url)
            resp = httpx.Response(429, request=req, text=f"Quota exceeded at {url}")
            resp.raise_for_status()
            return resp

    monkeypatch.setattr(indexer_mod.httpx, "Client", FailingClient)
    failing_embedder = indexer_mod.GeminiAPIEmbedder(
        api_key=secret_key,
        max_retries=1,
        base_backoff_seconds=0.01,
    )

    with pytest.raises(RuntimeError) as exc_info:
        failing_embedder.embed_documents(["test"])
    assert secret_key not in str(exc_info.value)
    assert "?key=[REDACTED]" in str(exc_info.value) or "HTTP 429" in str(exc_info.value)

    # Also verify /upload HTTP 500 error never leaks API key
    txt_path = tmp_path / "fail.txt"
    txt_path.write_text("Trigger embedding failure.", encoding="utf-8")
    app = create_app(
        settings=_make_settings(tmp_path, gemini_api_key=secret_key),
        embedder=failing_embedder,
    )
    with TestClient(app) as client:
        with txt_path.open("rb") as fh:
            resp = client.post(
                "/upload",
                data={"subject": "SEPM"},
                files={"file": ("fail.txt", fh, "text/plain")},
            )
    assert resp.status_code == 500
    assert secret_key not in resp.text
