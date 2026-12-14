from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from typing import Any, Literal, Optional, Sequence

from app.agent.graph import format_sources_xml
from app.agent.llm_router import LLMMode, LLMRouter, ProviderPreference
from app.db.sqlite_store import DocumentRecord, SQLiteStore
from app.ingestion.indexer import HybridIndexer, HybridSearchResult
from app.retrieval.reranker import CrossEncoderReranker, RerankedPassage

logger = logging.getLogger(__name__)

DifficultyLevel = Literal["Easy", "Medium", "Hard"]


def _parse_json_payload(text: str) -> Optional[dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _normalize_difficulty(raw: Any) -> DifficultyLevel:
    val = str(raw or "").strip().lower()
    if val == "easy":
        return "Easy"
    if val == "hard":
        return "Hard"
    return "Medium"


def _resolve_source(
    source_id: Any,
    fallback_file: Any,
    fallback_page: Any,
    source_map: dict[int, RerankedPassage],
    default_passage: RerankedPassage,
) -> RerankedPassage:
    try:
        sid = int(source_id)
        if sid in source_map:
            return source_map[sid]
    except (TypeError, ValueError):
        pass

    if fallback_file:
        fname = str(fallback_file).strip().lower()
        try:
            fpage = int(fallback_page)
        except (TypeError, ValueError):
            fpage = None
        for p in source_map.values():
            if p.file_name.lower() == fname and (fpage is None or p.page_number == fpage):
                return p
    return default_passage


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s*;\s*", clean)
    return [p.strip(" -•\t") for p in parts if len(p.strip(" -•\t")) >= 12]


def _normalize_quick_notes(
    raw_notes: Any,
    *,
    front: str,
    back: str,
    passage: RerankedPassage,
) -> dict[str, Any]:
    """Ensure quick_notes always contains 3 concise revision bullets and a key formula/definition."""
    bullets: list[str] = []
    key_item = ""

    if isinstance(raw_notes, dict):
        raw_bullets = raw_notes.get("bullets")
        if isinstance(raw_bullets, list):
            for b in raw_bullets:
                text = str(b or "").strip()
                if text:
                    bullets.append(text[:180])
        key_item = str(
            raw_notes.get("key_formula_or_definition")
            or raw_notes.get("key_point")
            or raw_notes.get("formula")
            or ""
        ).strip()

    fallback_pool = _split_sentences(back) + _split_sentences(passage.parent_text)
    for sent in fallback_pool:
        if len(bullets) >= 3:
            break
        trimmed = sent[:150]
        if trimmed not in bullets:
            bullets.append(trimmed)

    while len(bullets) < 3:
        if len(bullets) == 0:
            bullets.append(f"Core concept: {front[:120]}")
        elif len(bullets) == 1:
            bullets.append(f"Exam summary: {back[:120]}")
        else:
            bullets.append(
                f"Reference: {passage.file_name} (p. {passage.page_number})"
            )

    if not key_item:
        formula_match = re.search(
            r"([A-Za-z0-9_()]+\s*=\s*[^.;\n]{3,60})",
            f"{back} {passage.parent_text}",
        )
        if formula_match:
            key_item = formula_match.group(1).strip()
        else:
            key_item = (fallback_pool[0] if fallback_pool else back)[:180]

    return {
        "bullets": bullets[:3],
        "key_formula_or_definition": key_item[:220],
    }


def _load_scoped_passages(
    *,
    sqlite_store: SQLiteStore,
    indexer: HybridIndexer,
    reranker: CrossEncoderReranker,
    subject: Optional[str] = "all",
    doc_ids: Sequence[str] = (),
    topic: Optional[str] = None,
    fast_full_doc_max_pages: int = 20,
    fast_full_doc_max_chars: int = 48000,
    user_id: Optional[str] = None,
) -> tuple[Optional[str], list[RerankedPassage]]:
    clean_subject = (subject or "").strip()
    scoped_subject = (
        None if not clean_subject or clean_subject.lower() == "all" else clean_subject
    )

    all_docs = sqlite_store.list_documents(subject=scoped_subject, user_id=user_id)
    doc_id_set = {d for d in doc_ids if d}
    if doc_id_set:
        scoped_docs: list[DocumentRecord] = [
            d for d in sqlite_store.list_documents(user_id=user_id) if d.doc_id in doc_id_set
        ]
    else:
        scoped_docs = all_docs

    if not scoped_docs:
        return scoped_subject, []

    total_pages = sum(d.page_count for d in scoped_docs)
    passages: list[RerankedPassage] = []

    if total_pages <= fast_full_doc_max_pages:
        parents = []
        if doc_id_set:
            for did in doc_ids:
                if did in doc_id_set:
                    parents.extend(
                        sqlite_store.list_parent_chunks(doc_id=did, user_id=user_id)
                    )
        else:
            parents = sqlite_store.list_parent_chunks(
                subject=scoped_subject, user_id=user_id
            )

        total_chars = 0
        for p in parents:
            if total_chars >= fast_full_doc_max_chars:
                break
            remaining = fast_full_doc_max_chars - total_chars
            text = p.content[:remaining]
            total_chars += len(text)
            passages.append(
                RerankedPassage(
                    child_id=p.parent_id,
                    parent_id=p.parent_id,
                    doc_id=p.doc_id,
                    subject=p.subject,
                    file_name=p.file_name,
                    page_number=p.page_number,
                    page_numbers=p.page_numbers,
                    section_heading=p.heading,
                    rerank_score=1.0,
                    rrf_score=1.0,
                    child_text=text,
                    parent_text=text,
                )
            )
    else:
        search_query = (
            (topic or "").strip()
            or scoped_subject
            or "key concepts definitions theorems formulas exam topics"
        )
        merged: dict[str, HybridSearchResult] = {}
        # Use instant BM25-first retrieval so large multi-PDF subjects never time out on cloud free tiers
        if doc_id_set:
            for did in doc_ids:
                for hit in indexer.search_bm25_only(
                    query=search_query,
                    subject=None,
                    doc_id=did,
                    top_k=12,
                    user_id=user_id,
                ):
                    existing = merged.get(hit.child_id)
                    if existing is None or hit.rrf_score > existing.rrf_score:
                        merged[hit.child_id] = hit
        else:
            for hit in indexer.search_bm25_only(
                query=search_query,
                subject=scoped_subject,
                doc_id=None,
                top_k=15,
                user_id=user_id,
            ):
                merged[hit.child_id] = hit

        candidates = sorted(
            merged.values(), key=lambda h: h.rrf_score, reverse=True
        )[:12]
        if candidates:
            passages = [
                RerankedPassage(
                    child_id=h.child_id,
                    parent_id=h.parent_id,
                    doc_id=h.doc_id,
                    subject=h.subject,
                    file_name=h.file_name,
                    page_number=h.page_number,
                    page_numbers=h.page_numbers,
                    section_heading=h.heading,
                    rerank_score=h.rrf_score,
                    rrf_score=h.rrf_score,
                    child_text=h.child_text,
                    parent_text=h.parent_text,
                )
                for h in candidates
            ]

        # Fallback: if topic words had few/no exact BM25 matches, evenly sample parent chunks from scoped docs
        if len(passages) < 3:
            parents = []
            if doc_id_set:
                for did in doc_ids:
                    if did in doc_id_set:
                        parents.extend(
                            sqlite_store.list_parent_chunks(doc_id=did, user_id=user_id)
                        )
            else:
                parents = sqlite_store.list_parent_chunks(
                    subject=scoped_subject, user_id=user_id
                )
            if parents:
                step = max(1, len(parents) // 10)
                sampled = parents[::step][:10]
                seen_pids = {p.parent_id for p in passages}
                total_chars = sum(len(p.parent_text) for p in passages)
                for p in sampled:
                    if p.parent_id in seen_pids or total_chars >= fast_full_doc_max_chars:
                        continue
                    text = p.content[: max(500, fast_full_doc_max_chars - total_chars)]
                    total_chars += len(text)
                    passages.append(
                        RerankedPassage(
                            child_id=p.parent_id,
                            parent_id=p.parent_id,
                            doc_id=p.doc_id,
                            subject=p.subject,
                            file_name=p.file_name,
                            page_number=p.page_number,
                            page_numbers=p.page_numbers,
                            section_heading=p.heading,
                            rerank_score=0.5,
                            rrf_score=0.5,
                            child_text=text,
                            parent_text=text,
                        )
                    )

    return scoped_subject, passages


async def generate_flashcards_and_links(
    sqlite_store: SQLiteStore,
    indexer: HybridIndexer,
    reranker: CrossEncoderReranker,
    llm_router: LLMRouter,
    subject: Optional[str] = "all",
    doc_ids: Sequence[str] = (),
    topic: Optional[str] = None,
    count: int = 10,
    mode: Optional[LLMMode] = None,
    provider: Optional[ProviderPreference] = None,
    fast_full_doc_max_pages: int = 20,
    fast_full_doc_max_chars: int = 48000,
    user_id: Optional[str] = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Generate grounded study flashcards with quick_notes (3 revision bullets + key formula/definition)
    and cross-page/cross-PDF topic links, strictly scoped by user_id.
    """
    scoped_subject, passages = _load_scoped_passages(
        sqlite_store=sqlite_store,
        indexer=indexer,
        reranker=reranker,
        subject=subject,
        doc_ids=doc_ids,
        topic=topic,
        fast_full_doc_max_pages=fast_full_doc_max_pages,
        fast_full_doc_max_chars=fast_full_doc_max_chars,
        user_id=user_id,
    )

    if not passages:
        return {"cards": [], "topic_links": []}

    xml_sources, _ = format_sources_xml(passages)
    source_map = {idx: p for idx, p in enumerate(passages, start=1)}
    default_passage = passages[0]

    topic_clause = (
        f'Focus specifically on the topic: "{topic.strip()}".\n'
        if topic and topic.strip()
        else ""
    )
    system_prompt = (
        "You are an expert study-deck generator. Create active-recall flashcards, quick revision notes, "
        "and cross-topic conceptual links strictly grounded in the provided <source> PDF excerpts.\n"
        "Respond ONLY with valid JSON (no markdown fences, no commentary) matching this exact schema:\n"
        "{\n"
        '  "cards": [\n'
        "    {\n"
        '      "front": "Concise question or prompt",\n'
        '      "back": "Exam-ready grounded answer",\n'
        '      "quick_notes": {\n'
        '        "bullets": ["Revision bullet 1", "Revision bullet 2", "Revision bullet 3"],\n'
        '        "key_formula_or_definition": "Key formula, theorem, or crisp definition"\n'
        "      },\n"
        '      "source_id": 1,\n'
        '      "difficulty": "Easy|Medium|Hard"\n'
        "    }\n"
        "  ],\n"
        '  "topic_links": [\n'
        '    {"from_topic": "Concept A", "from_source_id": 1, "relation": "prerequisite for|contrasts with|used inside|supports", "to_topic": "Concept B", "to_source_id": 2, "explanation": "One crisp sentence explaining the connection."}\n'
        "  ]\n"
        "}"
    )
    user_prompt = (
        f"Sources:\n{xml_sources}\n\n"
        f"{topic_clause}"
        f"Generate exactly {count} high-yield flashcards (each with 3 quick_notes bullets and 1 key_formula_or_definition) "
        "and 3 to 6 topic_links across different pages/PDFs when available."
    )

    parsed: dict[str, Any] = {}
    try:
        res = await llm_router.acomplete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tier="smart",
            mode=mode,
            temperature=0.2,
            max_tokens=3072,
            preferred_provider=provider,
        )
        parsed = _parse_json_payload(res.content) or {}
    except Exception as exc:
        logger.warning("Flashcard LLM call fell back to deterministic extractor (%s)", exc)
    raw_cards = parsed.get("cards") if isinstance(parsed.get("cards"), list) else []
    raw_links = (
        parsed.get("topic_links") if isinstance(parsed.get("topic_links"), list) else []
    )

    cards: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_cards[:count], start=1):
        if not isinstance(item, dict):
            continue
        front = str(item.get("front") or "").strip()
        back = str(item.get("back") or "").strip()
        if not front or not back:
            continue
        src = _resolve_source(
            item.get("source_id"),
            item.get("file_name"),
            item.get("page_number"),
            source_map,
            default_passage,
        )
        base_id = str(item.get("id") or "").strip()
        if not base_id:
            digest = hashlib.md5(
                f"{src.doc_id}:{src.page_number}:{front}".encode("utf-8")
            ).hexdigest()[:10]
            base_id = f"card-{digest}"
        card_id = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
        seen_ids.add(card_id)

        cards.append(
            {
                "id": card_id,
                "front": front,
                "back": back,
                "quick_notes": _normalize_quick_notes(
                    item.get("quick_notes"),
                    front=front,
                    back=back,
                    passage=src,
                ),
                "doc_id": src.doc_id,
                "file_name": src.file_name,
                "page_number": src.page_number,
                "difficulty": _normalize_difficulty(item.get("difficulty")),
            }
        )

    if not cards and passages:
        for idx in range(min(count, len(passages))):
            src = passages[idx]
            sentences = _split_sentences(src.parent_text)
            answer_text = " ".join(sentences[:2]) if sentences else src.parent_text[:280].strip()
            concept = src.section_heading or (topic or src.subject)
            front = f"Explain {concept} ({src.file_name}, p. {src.page_number})."
            digest = hashlib.md5(f"{src.doc_id}:{src.page_number}:{idx}".encode("utf-8")).hexdigest()[:10]
            cards.append(
                {
                    "id": f"card-{digest}",
                    "front": front,
                    "back": answer_text[:450],
                    "quick_notes": _normalize_quick_notes(
                        None, front=front, back=answer_text, passage=src
                    ),
                    "doc_id": src.doc_id,
                    "file_name": src.file_name,
                    "page_number": src.page_number,
                    "difficulty": "Medium",
                }
            )

    topic_links: list[dict[str, Any]] = []
    for item in raw_links[:8]:
        if not isinstance(item, dict):
            continue
        from_topic = str(item.get("from_topic") or "").strip()
        to_topic = str(item.get("to_topic") or "").strip()
        relation = str(item.get("relation") or "relates to").strip()
        explanation = str(item.get("explanation") or "").strip()
        if not from_topic or not to_topic:
            continue
        from_src = _resolve_source(
            item.get("from_source_id"),
            item.get("from_file"),
            item.get("from_page"),
            source_map,
            default_passage,
        )
        to_src = _resolve_source(
            item.get("to_source_id"),
            item.get("to_file"),
            item.get("to_page"),
            source_map,
            passages[min(1, len(passages) - 1)],
        )
        topic_links.append(
            {
                "from_topic": from_topic,
                "from_file": from_src.file_name,
                "from_page": from_src.page_number,
                "from_doc_id": from_src.doc_id,
                "relation": relation,
                "to_topic": to_topic,
                "to_file": to_src.file_name,
                "to_page": to_src.page_number,
                "to_doc_id": to_src.doc_id,
                "explanation": explanation,
            }
        )

    if user_id and (cards or topic_links):
        sqlite_store.save_flashcard_deck(
            user_id=user_id,
            subject=scoped_subject,
            topic=topic,
            cards=cards,
            topic_links=topic_links,
        )

    return {"cards": cards, "topic_links": topic_links}


def _build_fallback_quiz_questions(
    passages: list[RerankedPassage],
    count: int,
    topic: Optional[str],
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for idx in range(count):
        src = passages[idx % len(passages)]
        sentences = _split_sentences(src.parent_text)
        fact = sentences[0] if sentences else src.parent_text[:180].strip()
        concept = src.section_heading or (topic or src.subject)
        is_short = idx >= max(1, round(count * 0.7))

        if is_short:
            questions.append(
                {
                    "id": f"q-{idx + 1}",
                    "question_type": "short_answer",
                    "question": f"Explain {concept} with key points based on {src.file_name} (p. {src.page_number}).",
                    "topic": concept[:80],
                    "marks": 4,
                    "options": [],
                    "correct_option": None,
                    "expected_answer": fact[:320],
                    "key_points": [w for w in re.findall(r"[A-Za-z0-9_]{4,}", fact)[:6]],
                    "explanation": fact[:260],
                    "doc_id": src.doc_id,
                    "file_name": src.file_name,
                    "page_number": src.page_number,
                }
            )
        else:
            distractors = [
                "It applies exclusively to unindexed hardware interrupts.",
                "It bypasses syllabus validation and disables state transitions.",
                "It operates only on static compile-time constants.",
            ]
            questions.append(
                {
                    "id": f"q-{idx + 1}",
                    "question_type": "mcq",
                    "question": f"Which statement accurately describes {concept} ({src.file_name}, p. {src.page_number})?",
                    "topic": concept[:80],
                    "marks": 1,
                    "options": [fact[:130], distractors[0], distractors[1], distractors[2]],
                    "correct_option": 0,
                    "expected_answer": fact[:130],
                    "key_points": [],
                    "explanation": fact[:240],
                    "doc_id": src.doc_id,
                    "file_name": src.file_name,
                    "page_number": src.page_number,
                }
            )
    return questions


async def generate_quiz(
    sqlite_store: SQLiteStore,
    indexer: HybridIndexer,
    reranker: CrossEncoderReranker,
    llm_router: LLMRouter,
    *,
    subject: Optional[str] = "all",
    doc_ids: Sequence[str] = (),
    topic: Optional[str] = None,
    count: int = 7,
    mode: Optional[LLMMode] = None,
    provider: Optional[ProviderPreference] = None,
    fast_full_doc_max_pages: int = 20,
    fast_full_doc_max_chars: int = 48000,
    user_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Generate a VTU-style 5-10 question Mock Exam (mixed MCQs + Short Answer) strictly grounded
    in the user's documents, saving the answer key in SQLite.
    """
    clamped_count = max(5, min(int(count), 10))
    scoped_subject, passages = _load_scoped_passages(
        sqlite_store=sqlite_store,
        indexer=indexer,
        reranker=reranker,
        subject=subject,
        doc_ids=doc_ids,
        topic=topic,
        fast_full_doc_max_pages=fast_full_doc_max_pages,
        fast_full_doc_max_chars=fast_full_doc_max_chars,
        user_id=user_id,
    )
    if not passages:
        raise ValueError("No indexed study materials found for this subject/topic.")

    xml_sources, _ = format_sources_xml(passages)
    source_map = {idx: p for idx, p in enumerate(passages, start=1)}
    default_passage = passages[0]

    mcq_target = max(3, round(clamped_count * 0.7))
    short_target = max(1, clamped_count - mcq_target)
    topic_clause = f'Focus on topic: "{topic.strip()}".\n' if topic and topic.strip() else ""

    system_prompt = (
        "You are a VTU university exam paper setter. Generate a Mock Exam with both Multiple Choice "
        "Questions (MCQs) and VTU-style Short-Answer Questions strictly grounded in <source> excerpts.\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question_type": "mcq",\n'
        '      "question": "Clear MCQ question",\n'
        '      "topic": "Specific concept/topic name",\n'
        '      "marks": 1,\n'
        '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
        '      "correct_option": 0,\n'
        '      "explanation": "Grounded explanation citing source fact",\n'
        '      "source_id": 1\n'
        "    },\n"
        "    {\n"
        '      "question_type": "short_answer",\n'
        '      "question": "VTU short-answer exam question (4-5 marks)",\n'
        '      "topic": "Specific concept/topic name",\n'
        '      "marks": 4,\n'
        '      "expected_answer": "Model exam answer with key terms",\n'
        '      "key_points": ["point 1", "point 2", "point 3"],\n'
        '      "explanation": "Grading rubric notes",\n'
        '      "source_id": 1\n'
        "    }\n"
        "  ]\n"
        "}"
    )
    user_prompt = (
        f"Sources:\n{xml_sources}\n\n"
        f"{topic_clause}"
        f"Generate exactly {clamped_count} questions total ({mcq_target} MCQs with 4 distinct options + "
        f"{short_target} short_answer questions)."
    )

    parsed: Optional[dict[str, Any]] = None
    try:
        res = await llm_router.acomplete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tier="smart",
            mode=mode,
            temperature=0.2,
            max_tokens=4096,
            preferred_provider=provider,
        )
        parsed = _parse_json_payload(res.content)
    except Exception as exc:
        logger.warning("Quiz LLM generation fell back to deterministic builder (%s)", exc)

    raw_questions = (
        parsed.get("questions")
        if parsed and isinstance(parsed.get("questions"), list)
        else []
    )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_questions[:clamped_count], start=1):
        if not isinstance(item, dict):
            continue
        q_text = str(item.get("question") or "").strip()
        if not q_text:
            continue
        q_type_raw = str(item.get("question_type") or "").strip().lower()
        q_type = "short_answer" if q_type_raw in ("short", "short_answer", "subjective") else "mcq"
        src = _resolve_source(
            item.get("source_id"),
            item.get("file_name"),
            item.get("page_number"),
            source_map,
            default_passage,
        )
        topic_label = str(item.get("topic") or src.section_heading or src.subject).strip()[:90]
        if q_type == "mcq":
            options = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
            if len(options) < 2:
                continue
            while len(options) < 4:
                options.append(f"None of the above ({len(options) + 1})")
            options = options[:4]
            try:
                correct_idx = int(item.get("correct_option", 0))
            except (TypeError, ValueError):
                correct_idx = 0
            correct_idx = max(0, min(correct_idx, 3))
            marks = int(item.get("marks") or 1)
            marks = max(1, min(marks, 5))
            normalized.append(
                {
                    "id": f"q-{idx}",
                    "question_type": "mcq",
                    "question": q_text,
                    "topic": topic_label,
                    "marks": marks,
                    "options": options,
                    "correct_option": correct_idx,
                    "expected_answer": options[correct_idx],
                    "key_points": [],
                    "explanation": str(item.get("explanation") or options[correct_idx]).strip(),
                    "doc_id": src.doc_id,
                    "file_name": src.file_name,
                    "page_number": src.page_number,
                }
            )
        else:
            expected = str(item.get("expected_answer") or item.get("explanation") or "").strip()
            if not expected:
                continue
            key_pts = [str(k).strip() for k in (item.get("key_points") or []) if str(k).strip()]
            marks = int(item.get("marks") or 4)
            marks = max(2, min(marks, 10))
            normalized.append(
                {
                    "id": f"q-{idx}",
                    "question_type": "short_answer",
                    "question": q_text,
                    "topic": topic_label,
                    "marks": marks,
                    "options": [],
                    "correct_option": None,
                    "expected_answer": expected,
                    "key_points": key_pts,
                    "explanation": str(item.get("explanation") or expected).strip(),
                    "doc_id": src.doc_id,
                    "file_name": src.file_name,
                    "page_number": src.page_number,
                }
            )

    if len(normalized) < 5:
        fallback = _build_fallback_quiz_questions(passages, clamped_count, topic)
        existing_texts = {q["question"] for q in normalized}
        for fq in fallback:
            if len(normalized) >= clamped_count:
                break
            if fq["question"] not in existing_texts:
                fq["id"] = f"q-{len(normalized) + 1}"
                normalized.append(fq)

    quiz_id = str(uuid.uuid4())
    total_marks = sum(int(q["marks"]) for q in normalized)
    if user_id:
        sqlite_store.save_quiz_session(
            quiz_id=quiz_id,
            user_id=user_id,
            subject=scoped_subject or "General",
            topic=topic,
            questions=normalized,
        )

    public_questions = [
        {
            "id": q["id"],
            "question_type": q["question_type"],
            "question": q["question"],
            "topic": q["topic"],
            "marks": q["marks"],
            "options": q["options"],
            "doc_id": q["doc_id"],
            "file_name": q["file_name"],
            "page_number": q["page_number"],
        }
        for q in normalized
    ]
    return {
        "quiz_id": quiz_id,
        "subject": scoped_subject or "General",
        "topic": topic,
        "total_marks": total_marks,
        "questions": public_questions,
    }


def _score_short_answer_keyword(
    student_answer: str,
    expected_answer: str,
    key_points: Sequence[str],
    max_marks: int,
) -> tuple[float, str]:
    ans_clean = (student_answer or "").strip().lower()
    if not ans_clean:
        return 0.0, f"No answer submitted. Key model answer: {expected_answer[:180]}"

    ref_tokens = set(
        re.findall(
            r"[a-z0-9]{4,}",
            f"{expected_answer} {' '.join(key_points)}".lower(),
        )
    )
    ans_tokens = set(re.findall(r"[a-z0-9]{4,}", ans_clean))
    if not ref_tokens:
        ratio = 1.0 if len(ans_clean) >= 20 else 0.5
    else:
        overlap = len(ref_tokens & ans_tokens) / max(1, min(len(ref_tokens), 8))
        ratio = min(1.0, max(0.0, overlap * 1.35))
    earned = round(ratio * max_marks * 2) / 2.0
    earned = min(float(max_marks), max(0.0, earned))
    feedback = (
        "Strong coverage of key concepts."
        if earned >= 0.75 * max_marks
        else "Partially covered — review the grounded model answer and cited page."
    )
    return earned, feedback


async def grade_quiz(
    sqlite_store: SQLiteStore,
    llm_router: LLMRouter,
    *,
    user_id: str,
    quiz_id: str,
    answers: Sequence[dict[str, Any]],
    mode: Optional[LLMMode] = None,
    provider: Optional[ProviderPreference] = None,
) -> dict[str, Any]:
    """
    Grade a user's submitted quiz answers against the stored session, return breakdown +
    weak topics, and persist quiz + weak-topic signals to study_activity for the dashboard.
    """
    session = sqlite_store.get_quiz_session(quiz_id, user_id)
    if session is None:
        raise KeyError("Quiz session not found.")

    # Idempotent: a quiz is graded once. Re-submitting returns the stored result and does
    # not log extra study activity (which previously inflated dashboard statistics).
    if session.get("result"):
        return session["result"]

    questions: list[dict[str, Any]] = session["questions"]
    subj = str(session.get("subject") or "General")
    answer_map = {str(a.get("question_id")): a for a in answers}

    breakdown: list[dict[str, Any]] = []
    weak_topics: list[str] = []
    earned_total = 0.0
    possible_total = 0

    for q in questions:
        qid = str(q["id"])
        qtype = q["question_type"]
        max_marks = int(q["marks"])
        possible_total += max_marks
        user_ans = answer_map.get(qid, {})

        if qtype == "mcq":
            sel_raw = user_ans.get("selected_option")
            try:
                sel = int(sel_raw) if sel_raw is not None else -1
            except (TypeError, ValueError):
                sel = -1
            correct_idx = int(q.get("correct_option", 0))
            is_correct = sel == correct_idx
            earned = float(max_marks) if is_correct else 0.0
            feedback = (
                "Correct!"
                if is_correct
                else f"Incorrect. Correct option: {q['options'][correct_idx]} — {q['explanation']}"
            )
            breakdown.append(
                {
                    "question_id": qid,
                    "question_type": qtype,
                    "question": q["question"],
                    "topic": q["topic"],
                    "marks": max_marks,
                    "earned_marks": earned,
                    "is_correct": is_correct,
                    "selected_option": sel if sel >= 0 else None,
                    "correct_option": correct_idx,
                    "expected_answer": q["expected_answer"],
                    "feedback": feedback,
                    "doc_id": q["doc_id"],
                    "file_name": q["file_name"],
                    "page_number": q["page_number"],
                }
            )
        else:
            text_ans = str(user_ans.get("text_answer") or "").strip()
            earned, feedback = _score_short_answer_keyword(
                text_ans,
                str(q.get("expected_answer") or ""),
                q.get("key_points") or [],
                max_marks,
            )
            if text_ans:
                try:
                    grade_prompt = (
                        "Grade the student's VTU short answer against the expected grounded answer.\n"
                        f"Question: {q['question']}\n"
                        f"Expected answer: {q['expected_answer']}\n"
                        f"Max marks: {max_marks}\n"
                        f"Student answer: {text_ans}\n"
                        'Respond strictly with JSON: {"earned_marks": <number>, "feedback": "1-2 concise sentences"}'
                    )
                    gres = await llm_router.acomplete(
                        messages=[
                            {"role": "system", "content": "You grade university exam answers fairly."},
                            {"role": "user", "content": grade_prompt},
                        ],
                        tier="fast",
                        mode=mode,
                        temperature=0.0,
                        max_tokens=160,
                        preferred_provider=provider,
                    )
                    gparsed = _parse_json_payload(gres.content)
                    if gparsed and gparsed.get("earned_marks") is not None:
                        llm_marks = float(gparsed["earned_marks"])
                        earned = min(float(max_marks), max(0.0, round(llm_marks * 2) / 2.0))
                        if gparsed.get("feedback"):
                            feedback = str(gparsed["feedback"]).strip()
                except Exception:
                    pass

            is_correct = earned >= 0.7 * max_marks
            breakdown.append(
                {
                    "question_id": qid,
                    "question_type": qtype,
                    "question": q["question"],
                    "topic": q["topic"],
                    "marks": max_marks,
                    "earned_marks": earned,
                    "is_correct": is_correct,
                    "selected_option": None,
                    "correct_option": None,
                    "expected_answer": q["expected_answer"],
                    "feedback": feedback,
                    "doc_id": q["doc_id"],
                    "file_name": q["file_name"],
                    "page_number": q["page_number"],
                }
            )

        earned_total += earned
        if earned < 0.7 * max_marks and q["topic"] not in weak_topics:
            weak_topics.append(str(q["topic"]))

    score_percent = (
        round((earned_total / possible_total) * 100.0, 1) if possible_total > 0 else 0.0
    )

    sqlite_store.log_study_activity(
        user_id=user_id,
        activity_type="quiz",
        subject=subj,
        topic=session.get("topic") or f"{subj} Mock Exam",
        score=score_percent,
        metadata={
            "quiz_id": quiz_id,
            "earned_marks": earned_total,
            "total_marks": possible_total,
            "has_granular_topics": bool(weak_topics),
        },
    )
    for wt in weak_topics[:5]:
        sqlite_store.log_study_activity(
            user_id=user_id,
            activity_type="quiz_weak_topic",
            subject=subj,
            topic=wt,
            score=score_percent,
            metadata={"quiz_id": quiz_id},
        )

    result = {
        "quiz_id": quiz_id,
        "subject": subj,
        "earned_marks": round(earned_total, 1),
        "total_marks": possible_total,
        "score_percent": score_percent,
        "weak_topics": weak_topics,
        "breakdown": breakdown,
    }
    sqlite_store.save_quiz_result(quiz_id, user_id, result)
    return result
