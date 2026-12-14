from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Awaitable, Callable, Literal, Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agent.llm_router import (
    LLMMode,
    LLMRouter,
    ProviderPreference,
    _is_configured_key,
    _is_fallback_error,
    format_friendly_llm_error,
    sanitize_error_message,
)
from app.db.sqlite_store import SQLiteStore
from app.ingestion.indexer import HybridIndexer, HybridSearchResult
from app.retrieval.reranker import CrossEncoderReranker, RerankedPassage

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "Not found in the uploaded PDFs."

_REFUSAL_RE = re.compile(
    r"^\s*(?:i['\u2019]?m sorry|sorry|i apologi[sz]e|i can['\u2019]?t|i cannot|i['\u2019]?m unable|i am unable)\b",
    re.IGNORECASE,
)


def _is_refusal(answer: str) -> bool:
    """Short model refusals ("I'm sorry, but I can't comply") should not carry citations."""
    text = (answer or "").strip()
    return len(text) <= 240 and "[" not in text and bool(_REFUSAL_RE.match(text))


_OVERVIEW_QUERY_RE = re.compile(
    r"\b(how many|count|total|all questions|list|summarize|summary|overview|syllabus|all modules|module\s*\d+.*\band\b.*module\s*\d+)\b",
    re.IGNORECASE,
)
_TWO_HOP_QUERY_RE = re.compile(
    r"(\b(answer|solve|explain)\b.*\b(q\d+|question\s*\d+|first|second|third|fourth|fifth|last)\b|"
    r"\b(q\d+|question\s*\d+)\b|"
    r"\b(related\s+topics?|across\s+pdfs?|other\s+pdfs?|connected\s+topics?)\b)",
    re.IGNORECASE,
)
_EXTERNAL_RESOURCE_RE = re.compile(
    r"\b(external\s+resources?|outside\s+(the\s+)?(pdfs?|docs?|documents?|notes?)|"
    r"beyond\s+(the\s+)?(pdfs?|docs?|documents?|notes?)|general\s+knowledge|"
    r"supplemental|include\s+external|use\s+external|also\s+from\s+(the\s+)?web)\b",
    re.IGNORECASE,
)
_FOLLOWUP_REF_RE = re.compile(
    r"\b(those|them|these|that|this|it|they|their|above|previous|prior|earlier|"
    r"framed|generated|listed|mentioned|point\s*\d+|question\s*\d+|q\d+|"
    r"answer\s+(all|those|them|these|now|each)|now\s+answer|from\s+(the\s+)?(pdf|pdfs|notes|docs)|"
    r"explain\s+more|elaborate|simplify|give\s+examples?)\b",
    re.IGNORECASE,
)


class AgentState(TypedDict):
    user_id: Optional[str]
    query: str
    original_query: str
    history: list[dict[str, str]]
    contextualized: bool
    allow_external: bool
    requested_subject: Optional[str]
    target_subject: Optional[str]
    doc_id: Optional[str]
    attached_doc_ids: list[str]
    mode: Optional[LLMMode]
    provider: Optional[ProviderPreference]
    study_mode: Literal["study", "exam", "eli5"]
    strict_grounding: bool
    full_doc_mode: bool
    two_hop_concepts: list[str]
    sub_queries: list[str]
    candidates: list[HybridSearchResult]
    passages: list[RerankedPassage]
    is_relevant: bool
    grader_reason: str
    retry_count: int
    answer: str
    citations: list[dict[str, Any]]
    model_used: Optional[str]


def _parse_json_object(text: str) -> Optional[dict[str, Any]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _parse_json_list(text: str) -> Optional[list[str]]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            items = [str(x).strip() for x in parsed if str(x).strip()]
            return items or None
    except Exception:
        return None
    return None


def format_sources_xml(
    passages: list[RerankedPassage],
    max_total_chars: int = 20000,
) -> tuple[str, list[dict[str, Any]]]:
    """Wrap parent passages in <source id="..." file="..." page="..."> XML tags within token budget."""
    blocks: list[str] = []
    citations: list[dict[str, Any]] = []
    seen_citation_keys: set[tuple[str, int]] = set()
    remaining_budget = max(2000, int(max_total_chars))
    for idx, passage in enumerate(passages, start=1):
        if remaining_budget <= 120:
            break
        safe_file = passage.file_name.replace('"', "'")
        safe_subject = passage.subject.replace('"', "'")
        safe_heading = passage.section_heading.replace('"', "'")
        body_text = passage.parent_text[:remaining_budget]
        remaining_budget -= len(body_text)
        blocks.append(
            f'<source id="{idx}" file="{safe_file}" page="{passage.page_number}" '
            f'subject="{safe_subject}" heading="{safe_heading}">\n'
            f"{body_text}\n"
            f"</source>"
        )
        snippet = passage.child_text.strip()
        if len(snippet) > 280:
            snippet = snippet[:277].rstrip() + "..."
        cit_key = (str(passage.doc_id), int(passage.page_number))
        if cit_key not in seen_citation_keys:
            seen_citation_keys.add(cit_key)
            citations.append(
                {
                    "source_id": idx,
                    "doc_id": passage.doc_id,
                    "file_name": passage.file_name,
                    "subject": passage.subject,
                    "page_number": passage.page_number,
                    "page_numbers": passage.page_numbers,
                    "section_heading": passage.section_heading,
                    "parent_id": passage.parent_id,
                    "child_id": passage.child_id,
                    "rerank_score": passage.rerank_score,
                    "snippet": snippet,
                }
            )
    return "\n\n".join(blocks), citations


class AgenticRAGGraph:
    """
    LangGraph-orchestrated Agentic CRAG workflow:
    subject_router -> query_decomposer -> hybrid_retriever -> reranker ->
    crag_grader -> (query_rewriter loop up to 2 retries | grounded_synthesizer).
    """

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        indexer: HybridIndexer,
        reranker: CrossEncoderReranker,
        llm_router: LLMRouter,
        candidate_k: int = 15,
        rerank_top_k: int = 8,
        max_retries: int = 2,
        fast_full_doc_max_pages: int = 20,
        fast_full_doc_max_chars: int = 20000,
        retrieval_timeout_s: float = 10.0,
        enable_llm_rerank: bool = True,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.indexer = indexer
        self.reranker = reranker
        self.llm_router = llm_router
        self.candidate_k = candidate_k
        self.rerank_top_k = rerank_top_k
        self.max_retries = max_retries
        self.fast_full_doc_max_pages = fast_full_doc_max_pages
        self.fast_full_doc_max_chars = fast_full_doc_max_chars
        self.retrieval_timeout_s = max(1.0, float(retrieval_timeout_s))
        self.enable_llm_rerank = enable_llm_rerank
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("contextualize_query", self._contextualize_query)
        builder.add_node("subject_router", self._subject_router)
        builder.add_node("full_doc_loader", self._full_doc_loader)
        builder.add_node("two_hop_retriever", self._two_hop_retriever)
        builder.add_node("query_decomposer", self._query_decomposer)
        builder.add_node("hybrid_retriever", self._hybrid_retriever)
        builder.add_node("reranker", self._reranker_node)
        builder.add_node("crag_grader", self._crag_grader)
        builder.add_node("query_rewriter", self._query_rewriter)
        builder.add_node("grounded_synthesizer", self._grounded_synthesizer)

        builder.add_edge(START, "contextualize_query")
        builder.add_edge("contextualize_query", "subject_router")
        builder.add_conditional_edges(
            "subject_router",
            self._route_after_subject,
            {
                "full_doc_loader": "full_doc_loader",
                "two_hop_retriever": "two_hop_retriever",
                "query_decomposer": "query_decomposer",
            },
        )
        builder.add_edge("full_doc_loader", "grounded_synthesizer")
        builder.add_edge("two_hop_retriever", "grounded_synthesizer")
        builder.add_edge("query_decomposer", "hybrid_retriever")
        builder.add_edge("hybrid_retriever", "reranker")
        builder.add_edge("reranker", "crag_grader")
        builder.add_conditional_edges(
            "crag_grader",
            self._route_after_grade,
            {
                "query_rewriter": "query_rewriter",
                "grounded_synthesizer": "grounded_synthesizer",
            },
        )
        builder.add_edge("query_rewriter", "hybrid_retriever")
        builder.add_edge("grounded_synthesizer", END)
        return builder.compile()

    def _effective_attached_ids(self, state: AgentState) -> list[str]:
        ids: list[str] = []
        for did in state.get("attached_doc_ids") or []:
            if did and did not in ids:
                ids.append(did)
        single = state.get("doc_id")
        if single and single not in ids:
            ids.append(single)
        return ids

    def _route_after_subject(self, state: AgentState) -> str:
        user_id = state.get("user_id")
        attached_ids = self._effective_attached_ids(state)
        query = state.get("query", "")
        target_subject = state.get("target_subject")
        all_docs = self.sqlite_store.list_documents(
            subject=target_subject, user_id=user_id
        )
        fast_path_enabled = (
            self.fast_full_doc_max_pages != 0 and self.fast_full_doc_max_chars > 0
        )

        if attached_ids:
            attached_docs = [
                d
                for d in self.sqlite_store.list_documents(user_id=user_id)
                if d.doc_id in attached_ids
            ]
            if attached_docs:
                if _TWO_HOP_QUERY_RE.search(query):
                    return "two_hop_retriever"
                if _OVERVIEW_QUERY_RE.search(query):
                    return "full_doc_loader"
                if fast_path_enabled:
                    attached_chars = self.sqlite_store.get_scoped_char_count(
                        doc_ids=attached_ids, user_id=user_id
                    )
                    if 0 < attached_chars <= self.fast_full_doc_max_chars:
                        return "full_doc_loader"
                return "query_decomposer"

        if not all_docs:
            return "query_decomposer"

        if _TWO_HOP_QUERY_RE.search(query):
            return "two_hop_retriever"

        if _OVERVIEW_QUERY_RE.search(query):
            return "full_doc_loader"

        if fast_path_enabled:
            scoped_chars = self.sqlite_store.get_scoped_char_count(
                subject=target_subject, user_id=user_id
            )
            if 0 < scoped_chars <= self.fast_full_doc_max_chars:
                return "full_doc_loader"
        return "query_decomposer"

    def _load_ordered_parents_as_passages(
        self,
        doc_ids: Optional[list[str]],
        subject: Optional[str],
        char_budget: int,
        user_id: Optional[str] = None,
    ) -> list[RerankedPassage]:
        parents = []
        if doc_ids:
            for did in doc_ids:
                parents.extend(
                    self.sqlite_store.list_parent_chunks(doc_id=did, user_id=user_id)
                )
        else:
            parents = self.sqlite_store.list_parent_chunks(
                subject=subject, user_id=user_id
            )

        passages: list[RerankedPassage] = []
        total_chars = 0
        for p in parents:
            if total_chars >= char_budget:
                break
            remaining = char_budget - total_chars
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
        return passages

    async def _full_doc_loader(self, state: AgentState) -> dict[str, Any]:
        attached_ids = self._effective_attached_ids(state)
        passages = self._load_ordered_parents_as_passages(
            doc_ids=attached_ids if attached_ids else None,
            subject=state.get("target_subject"),
            char_budget=self.fast_full_doc_max_chars,
            user_id=state.get("user_id"),
        )
        return {
            "passages": passages,
            "is_relevant": bool(passages),
            "full_doc_mode": True,
            "grader_reason": "Fast Full-Doc Path loaded scoped pages.",
        }

    async def _two_hop_retriever(self, state: AgentState) -> dict[str, Any]:
        """
        Two-Hop Cross-PDF retrieval:
        Hop 1: Load attached PDF(s) (or primary matching passages) and extract the target
               question text + core technical search concepts.
        Hop 2: Search across ALL other uploaded PDFs in the subject using those concepts,
               returning up to 10 diverse passages spanning multiple files and pages.
        """
        user_id = state.get("user_id")
        attached_ids = self._effective_attached_ids(state)
        attached_set = set(attached_ids)
        target_subject = state.get("target_subject")

        hop1_passages = (
            self._load_ordered_parents_as_passages(
                doc_ids=attached_ids,
                subject=None,
                char_budget=min(16000, self.fast_full_doc_max_chars // 2),
                user_id=user_id,
            )
            if attached_ids
            else []
        )

        # If no PDF was explicitly attached, run an initial hybrid pass for Hop 1 context
        if not hop1_passages:
            initial_hits = await self._safe_hybrid_search(
                query=state["query"],
                subject=target_subject,
                doc_id=None,
                top_k=self.candidate_k,
                user_id=user_id,
            )
            hop1_passages = await asyncio.to_thread(
                self.reranker.rerank,
                query=state["query"],
                candidates=initial_hits,
                top_k=4,
                max_candidates=self.candidate_k,
                user_id=user_id,
            )

        extracted_concepts: list[str] = [state["query"]]
        if hop1_passages:
            hop1_preview = "\n\n".join(
                f"[{p.file_name} p.{p.page_number}]\n{p.parent_text[:1500]}"
                for p in hop1_passages[:6]
            )
            concept_prompt = (
                "Extract the specific question or topic referenced by the user from the attached "
                "document excerpts, and produce 2 to 4 focused search queries of core technical "
                "concepts to look up in textbook/notes PDFs.\n"
                f"User query: {state['query']}\n\n"
                f"Document excerpts:\n{hop1_preview}\n\n"
                'Respond strictly with a JSON array of 2 to 4 search query strings.'
            )
            try:
                res = await self.llm_router.acomplete(
                    messages=[
                        {
                            "role": "system",
                            "content": "You extract question text and core technical concepts for cross-PDF retrieval.",
                        },
                        {"role": "user", "content": concept_prompt},
                    ],
                    tier="fast",
                    mode=state.get("mode"),
                    temperature=0.0,
                    max_tokens=240,
                    preferred_provider=state.get("provider"),
                )
                parsed_concepts = _parse_json_list(res.content)
                if parsed_concepts:
                    extracted_concepts = parsed_concepts[:4]
            except Exception as exc:
                logger.warning("two_hop concept extraction fallback (%s)", exc)

        # Hop 2: Search across ALL uploaded PDFs in subject (prioritizing non-attached PDFs)
        merged_hits: dict[str, HybridSearchResult] = {}
        for concept_query in extracted_concepts:
            hits = await self._safe_hybrid_search(
                query=concept_query,
                subject=target_subject,
                doc_id=None,
                top_k=self.candidate_k,
                user_id=user_id,
            )
            for hit in hits:
                existing = merged_hits.get(hit.child_id)
                if existing is None or hit.rrf_score > existing.rrf_score:
                    merged_hits[hit.child_id] = hit

        # Prefer non-attached documents for Hop 2 when other PDFs exist
        all_hits = sorted(merged_hits.values(), key=lambda h: h.rrf_score, reverse=True)
        other_hits = [h for h in all_hits if h.doc_id not in attached_set]
        hop2_candidates = (other_hits if other_hits else all_hits)[: self.candidate_k]

        reranked_hop2 = await asyncio.to_thread(
            self.reranker.rerank,
            query=" ".join(extracted_concepts),
            candidates=hop2_candidates,
            top_k=20,
            max_candidates=self.candidate_k,
            user_id=user_id,
        )
        diverse_hop2 = self._select_diverse_passages(reranked_hop2, limit=10)

        # Combine Hop 1 attached passages + Hop 2 diverse cross-PDF passages (dedup by parent_id)
        combined: list[RerankedPassage] = []
        seen_parents: set[str] = set()
        for p in [*hop1_passages, *diverse_hop2]:
            if p.parent_id in seen_parents:
                continue
            seen_parents.add(p.parent_id)
            combined.append(p)

        return {
            "passages": combined,
            "two_hop_concepts": extracted_concepts,
            "is_relevant": bool(combined),
            "full_doc_mode": True,
            "grader_reason": "Two-hop cross-PDF retrieval completed.",
        }

    @staticmethod
    def _select_diverse_passages(
        passages: list[RerankedPassage],
        limit: int = 10,
    ) -> list[RerankedPassage]:
        """Select up to `limit` passages while ensuring multi-document and multi-page diversity."""
        if len(passages) <= limit:
            return passages

        by_doc: dict[str, list[RerankedPassage]] = {}
        for p in passages:
            by_doc.setdefault(p.doc_id, []).append(p)

        selected: list[RerankedPassage] = []
        seen_pages: set[tuple[str, int]] = set()
        doc_queues = list(by_doc.values())

        # Round-robin across documents first for broad file & page coverage
        while len(selected) < limit and any(doc_queues):
            next_queues: list[list[RerankedPassage]] = []
            for q in doc_queues:
                while q and (q[0].doc_id, q[0].page_number) in seen_pages:
                    q.pop(0)
                if q and len(selected) < limit:
                    pick = q.pop(0)
                    selected.append(pick)
                    seen_pages.add((pick.doc_id, pick.page_number))
                if q:
                    next_queues.append(q)
            doc_queues = next_queues

        # Fill any remaining slots in score order
        if len(selected) < limit:
            selected_ids = {p.parent_id for p in selected}
            for p in passages:
                if p.parent_id not in selected_ids:
                    selected.append(p)
                    selected_ids.add(p.parent_id)
                    if len(selected) >= limit:
                        break

        return selected

    @staticmethod
    def _fallback_contextualize(raw_query: str, recent_history: list[dict[str, str]]) -> str:
        """Deterministic fallback that pulls prior questions/topics when LLM rewrite is unavailable."""
        snippets: list[str] = []
        for msg in reversed(recent_history):
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            snippets.append(content[:900])
            if len(snippets) >= 2:
                break
        if not snippets:
            return raw_query
        prior_context = " | ".join(reversed(snippets))
        return f"{raw_query}\n\nPrior turn context: {prior_context}"

    async def _contextualize_query(self, state: AgentState) -> dict[str, Any]:
        """
        Inspect up to the last 6 messages of conversation history and rewrite
        follow-ups referencing prior turns into a self-contained retrieval query
        before searching Qdrant/SQLite.
        """
        raw_query = state["query"].strip()
        strict = state.get("strict_grounding", True)
        allow_external = (not strict) or bool(_EXTERNAL_RESOURCE_RE.search(raw_query))

        raw_history = state.get("history") or []
        recent_history = [
            {
                "role": str(m.get("role", "user")).strip().lower(),
                "content": str(m.get("content", "")).strip(),
            }
            for m in raw_history[-6:]
            if isinstance(m, dict) and str(m.get("content", "")).strip()
        ]

        if not recent_history:
            return {
                "original_query": raw_query,
                "query": raw_query,
                "contextualized": False,
                "allow_external": allow_external,
            }

        needs_rewrite = bool(_FOLLOWUP_REF_RE.search(raw_query)) or len(raw_query.split()) <= 12
        if not needs_rewrite:
            return {
                "original_query": raw_query,
                "query": raw_query,
                "contextualized": False,
                "allow_external": allow_external,
            }

        history_lines: list[str] = []
        for msg in recent_history:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            trimmed = msg["content"][:1600]
            history_lines.append(f"{role_label}: {trimmed}")
        history_block = "\n\n".join(history_lines)

        prompt = (
            "Given the recent conversation history and the user's latest follow-up message, "
            "rewrite the latest message into a completely self-contained search and study query.\n"
            "Rules:\n"
            "1. If the user says 'answer those framed questions', 'explain point 2', 'now answer from the PDF', "
            "or refers to 'them/those/that/above', explicitly copy or include the exact questions, numbered points, "
            "and technical topics from the prior turn so document retrieval finds every relevant page.\n"
            "2. Preserve whether the user asks to include external resources or general knowledge.\n"
            "3. If the latest message is already completely standalone, return it unchanged.\n\n"
            f"Conversation History (last {len(recent_history)} messages):\n{history_block}\n\n"
            f"Latest User Message: {raw_query}\n\n"
            'Respond strictly with JSON: {"rewritten_query": "<self-contained query>", "allow_external": true|false}'
        )

        rewritten = raw_query
        try:
            res = await self.llm_router.acomplete(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You contextualize follow-up study queries into self-contained retrieval "
                            "queries containing exact prior questions and topics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                tier="fast",
                mode=state.get("mode"),
                temperature=0.0,
                max_tokens=450,
                preferred_provider=state.get("provider"),
            )
            parsed = _parse_json_object(res.content)
            if parsed and str(parsed.get("rewritten_query") or "").strip():
                rewritten = str(parsed["rewritten_query"]).strip()
                if parsed.get("allow_external") is True:
                    allow_external = True
            elif res.content.strip() and not res.content.strip().startswith("{"):
                rewritten = res.content.strip()
        except Exception as exc:
            logger.warning("contextualize_query LLM fallback (%s)", exc)
            rewritten = self._fallback_contextualize(raw_query, recent_history)

        if rewritten == raw_query and _FOLLOWUP_REF_RE.search(raw_query):
            rewritten = self._fallback_contextualize(raw_query, recent_history)

        return {
            "original_query": raw_query,
            "query": rewritten,
            "contextualized": rewritten != raw_query,
            "allow_external": allow_external,
        }

    async def _subject_router(self, state: AgentState) -> dict[str, Any]:
        requested = (state.get("requested_subject") or "").strip()
        if requested and requested.lower() != "all":
            return {"target_subject": requested}

        attached_ids = self._effective_attached_ids(state)
        docs = self.sqlite_store.list_documents(user_id=state.get("user_id"))
        if attached_ids:
            attached_subjects = sorted(
                {d.subject for d in docs if d.doc_id in attached_ids}
            )
            if len(attached_subjects) == 1:
                return {"target_subject": attached_subjects[0]}
            return {"target_subject": None}

        subjects = sorted({d.subject for d in docs})
        if not subjects:
            return {"target_subject": None}
        if len(subjects) == 1:
            return {"target_subject": subjects[0]}

        query_lower = state["query"].lower()
        for subj in subjects:
            if re.search(rf"\b{re.escape(subj.lower())}\b", query_lower):
                return {"target_subject": subj}

        prompt = (
            "Select the single most relevant subject for the user's question from this list, "
            'or "ALL" if multiple subjects apply.\n'
            f"Subjects: {json.dumps(subjects)}\n"
            f"Question: {state['query']}\n"
            'Respond strictly with JSON: {"subject": "<subject_or_ALL>"}'
        )
        try:
            res = await self.llm_router.acomplete(
                messages=[
                    {"role": "system", "content": "You route questions to study subjects."},
                    {"role": "user", "content": prompt},
                ],
                tier="fast",
                mode=state.get("mode"),
                temperature=0.0,
                max_tokens=128,
            )
            parsed = _parse_json_object(res.content)
            chosen = str((parsed or {}).get("subject", "ALL")).strip()
            for subj in subjects:
                if subj.lower() == chosen.lower():
                    return {"target_subject": subj}
        except Exception as exc:
            logger.warning("subject_router LLM fallback to ALL (%s)", exc)
        return {"target_subject": None}

    async def _query_decomposer(self, state: AgentState) -> dict[str, Any]:
        query = state["query"].strip()
        is_complex = len(query.split()) > 12 or bool(
            re.search(r"\b(and|compare|vs|versus)\b", query, re.IGNORECASE)
        )
        if not is_complex:
            return {"sub_queries": [query]}

        prompt = (
            "Break the user's study question into 1 to 3 concise search queries for PDF retrieval. "
            "If the question is already focused, return a single-item list.\n"
            f"Question: {query}\n"
            'Respond strictly with a JSON array of strings, e.g. ["query 1"].'
        )
        try:
            res = await self.llm_router.acomplete(
                messages=[
                    {"role": "system", "content": "You decompose questions into search queries."},
                    {"role": "user", "content": prompt},
                ],
                tier="fast",
                mode=state.get("mode"),
                temperature=0.0,
                max_tokens=200,
                preferred_provider=state.get("provider"),
            )
            items = _parse_json_list(res.content)
            if items:
                return {"sub_queries": items[:3]}
        except Exception as exc:
            logger.warning("query_decomposer fallback to original query (%s)", exc)
        return {"sub_queries": [query]}

    async def _safe_hybrid_search(
        self,
        *,
        query: str,
        subject: Optional[str],
        doc_id: Optional[str],
        top_k: int,
        user_id: Optional[str],
    ) -> list[HybridSearchResult]:
        """Run hybrid search in a worker thread with a strict timeout, falling back to instant BM25."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self.indexer.search,
                    query=query,
                    subject=subject,
                    doc_id=doc_id,
                    top_k=top_k,
                    user_id=user_id,
                ),
                timeout=self.retrieval_timeout_s,
            )
        except Exception as exc:
            logger.warning(
                "Hybrid retrieval timed out or errored (%s); falling back to fast SQLite BM25.",
                exc,
            )
            return await asyncio.to_thread(
                self.indexer.search_bm25_only,
                query=query,
                subject=subject,
                doc_id=doc_id,
                top_k=top_k,
                user_id=user_id,
            )

    async def _hybrid_retriever(self, state: AgentState) -> dict[str, Any]:
        sub_queries = state.get("sub_queries") or [state["query"]]
        merged: dict[str, HybridSearchResult] = {}
        user_id = state.get("user_id")

        for sq in sub_queries:
            hits = await self._safe_hybrid_search(
                query=sq,
                subject=state.get("target_subject"),
                doc_id=state.get("doc_id"),
                top_k=self.candidate_k,
                user_id=user_id,
            )
            for hit in hits:
                existing = merged.get(hit.child_id)
                if existing is None or hit.rrf_score > existing.rrf_score:
                    merged[hit.child_id] = hit

        sorted_candidates = sorted(
            merged.values(),
            key=lambda h: h.rrf_score,
            reverse=True,
        )[: self.candidate_k]
        return {"candidates": sorted_candidates}

    async def _reranker_node(self, state: AgentState) -> dict[str, Any]:
        candidates = state.get("candidates") or []
        user_id = state.get("user_id")
        if not candidates:
            return {"passages": []}

        if self.reranker.enable_reranker:
            try:
                passages = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.reranker.rerank,
                        query=state["query"],
                        candidates=candidates,
                        top_k=self.rerank_top_k,
                        max_candidates=self.candidate_k,
                        user_id=user_id,
                    ),
                    timeout=self.retrieval_timeout_s,
                )
                return {"passages": passages}
            except Exception as exc:
                logger.warning("Reranker timed out or failed (%s); using fast RRF order.", exc)

        # Lightweight ~0.4s Groq listwise rerank when heavy CPU ONNX reranker is disabled
        if (
            self.enable_llm_rerank
            and _is_configured_key(getattr(self.llm_router, "groq_api_key", None))
            and state.get("mode") != "offline"
            and state.get("provider") not in ("gemini", "ollama")
            and len(candidates) > 1
        ):
            passages = await self.reranker.rerank_with_llm(
                query=state["query"],
                candidates=candidates,
                llm_router=self.llm_router,
                top_k=self.rerank_top_k,
                max_candidates=min(12, self.candidate_k),
                user_id=user_id,
            )
            return {"passages": passages}

        passages = await asyncio.to_thread(
            self.reranker.rerank,
            query=state["query"],
            candidates=candidates,
            top_k=self.rerank_top_k,
            max_candidates=self.candidate_k,
            user_id=user_id,
        )
        return {"passages": passages}

    async def _crag_grader(self, state: AgentState) -> dict[str, Any]:
        passages = state.get("passages") or []
        if not passages:
            return {
                "is_relevant": False,
                "grader_reason": "No candidate passages found in index.",
            }

        preview_lines = []
        for idx, p in enumerate(passages, start=1):
            snippet = p.parent_text[:500].replace("\n", " ")
            preview_lines.append(
                f"[{idx}] ({p.file_name}, Page {p.page_number}): {snippet}"
            )
        context_preview = "\n".join(preview_lines)

        prompt = (
            "Determine whether ANY of the retrieved PDF passages are relevant to the user's question, "
            "syllabus, question paper, or concepts. Mark sufficient=true if there is useful or partial "
            "evidence; mark sufficient=false ONLY if the passages are completely unrelated.\n"
            f"Question: {state['query']}\n\n"
            f"Passages:\n{context_preview}\n\n"
            'Respond strictly with JSON: {"sufficient": true|false, "reason": "short explanation"}'
        )
        try:
            res = await self.llm_router.acomplete(
                messages=[
                    {
                        "role": "system",
                        "content": "You grade retrieval relevance leniently for grounded QA.",
                    },
                    {"role": "user", "content": prompt},
                ],
                tier="fast",
                mode=state.get("mode"),
                temperature=0.0,
                max_tokens=160,
                preferred_provider=state.get("provider"),
            )
            parsed = _parse_json_object(res.content)
            if parsed is not None and "sufficient" in parsed:
                sufficient = bool(parsed["sufficient"])
                reason = str(parsed.get("reason") or "")
                return {"is_relevant": sufficient, "grader_reason": reason}

            lowered = res.content.lower()
            if "insufficient" in lowered or '"sufficient": false' in lowered:
                return {"is_relevant": False, "grader_reason": res.content.strip()[:160]}
            return {"is_relevant": True, "grader_reason": "Grader accepted passages."}
        except Exception as exc:
            logger.warning("crag_grader fallback (%s)", exc)
            return {"is_relevant": bool(passages), "grader_reason": "Fallback relevance check."}

    def _route_after_grade(self, state: AgentState) -> str:
        if not state.get("is_relevant") and state.get("retry_count", 0) < self.max_retries:
            return "query_rewriter"
        return "grounded_synthesizer"

    async def _query_rewriter(self, state: AgentState) -> dict[str, Any]:
        next_retry = state.get("retry_count", 0) + 1
        prev_queries = state.get("sub_queries") or [state["query"]]
        prompt = (
            "The previous search queries did not retrieve sufficient evidence from the PDFs. "
            "Rewrite and broaden the search queries using alternative terminology or key concepts.\n"
            f"Original question: {state['query']}\n"
            f"Previous queries: {json.dumps(prev_queries)}\n"
            f"Reason: {state.get('grader_reason', '')}\n"
            'Respond strictly with a JSON array of 1 to 2 rewritten search queries.'
        )
        rewritten = [state["query"]]
        try:
            res = await self.llm_router.acomplete(
                messages=[
                    {"role": "system", "content": "You rewrite search queries to improve recall."},
                    {"role": "user", "content": prompt},
                ],
                tier="fast",
                mode=state.get("mode"),
                temperature=0.2,
                max_tokens=180,
            )
            items = _parse_json_list(res.content)
            if items:
                rewritten = items[:2]
        except Exception as exc:
            logger.warning("query_rewriter fallback (%s)", exc)
        return {"retry_count": next_retry, "sub_queries": rewritten}

    async def _grounded_synthesizer(
        self,
        state: AgentState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        configurable = config.get("configurable") or {}
        on_token: Optional[Callable[[str], Awaitable[None]]] = configurable.get("on_token")

        passages = state.get("passages") or []
        strict = state.get("strict_grounding", True)
        allow_external = state.get("allow_external", False) or (not strict)

        if (not passages or (strict and not state.get("is_relevant"))) and not allow_external:
            if on_token is not None:
                await on_token(NOT_FOUND_MESSAGE)
            return {
                "answer": NOT_FOUND_MESSAGE,
                "citations": [],
                "model_used": None,
            }

        context_budget = self.fast_full_doc_max_chars if self.fast_full_doc_max_chars > 0 else 20000
        xml_sources, citations = (
            format_sources_xml(passages, max_total_chars=min(context_budget, 20000))
            if passages
            else ("", [])
        )
        study_mode = state.get("study_mode", "study")
        if study_mode == "exam":
            style_instruction = (
                "Format the response for quick exam revision: lead with a concise summary, "
                "use crisp bullet points, highlight key definitions/formulas, and keep explanations focused."
            )
        elif study_mode == "eli5":
            style_instruction = (
                "Explain Like I'm 5 (ELI5): use simple everyday analogies, plain intuitive language, "
                "and step-by-step bite-sized explanations before any technical terms, while still attaching "
                "accurate [id] citations to document-grounded facts."
            )
        else:
            style_instruction = (
                "Provide a thorough, clear explanation structured with helpful markdown headings and examples."
            )

        if allow_external:
            if passages:
                grounding_instruction = (
                    "External/supplemental mode is active: use the provided <source> excerpts as your primary "
                    "grounded evidence with inline [id] citations (displayed as [File · p. X] pills), AND whenever "
                    "the uploaded documents only partially answer the question or the user asked for external resources, "
                    'add a clearly labeled "## Supplemental Explanation (External Resources)" section containing '
                    "well-structured general conceptual answers kept strictly distinct from PDF-cited facts. "
                    f'Never refuse with "{NOT_FOUND_MESSAGE}".'
                )
            else:
                grounding_instruction = (
                    "No matching passages were retrieved from the uploaded documents. Explicitly state that no "
                    "direct match was found in the uploaded files, and then provide a helpful, clearly labeled "
                    '"## Supplemental Explanation (External Resources)" answering the user\'s question clearly. '
                    f'Do NOT stop at "{NOT_FOUND_MESSAGE}".'
                )
        else:
            grounding_instruction = (
                f'If the provided sources do not contain the answer, respond exactly with: "{NOT_FOUND_MESSAGE}"'
            )

        if strict:
            # Strict grounding: no unsourced "extra notes". Every statement must be
            # supported by a <source>; this prevents answers drifting beyond the documents.
            extras_instruction = (
                "4. Stay focused on the question. Do NOT add facts, examples, mnemonics, exam tips or "
                "related topics that are not stated in the provided <source> excerpts, and never attach a "
                "[n] citation to a statement the cited source does not support."
            )
        else:
            extras_instruction = (
                '4. End with a short, clearly labeled "## Extra Study Notes & Related Concepts" section '
                "containing helpful conceptual explanations, exam tips, and connected topics (citing any "
                "related document pages with [n] and keeping general conceptual explanations distinct "
                "from document-cited facts)."
            )

        system_prompt = (
            "You are a clear, systematic study assistant (modeled on Gemini/Claude). "
            "Answer using the provided <source> excerpts from the user's documents:\n"
            "1. Lead with a crisp, direct summary answering the question.\n"
            "2. Organize details using clean numbered headings, structured bullet points, and Markdown tables "
            "(for comparisons such as Question Paper vs. Syllabus or pros/cons).\n"
            '3. Attach concise inline [n] citations from the <source id="..."> tags next to every document-grounded fact '
            "and at the end of each topic/section or key bullet.\n"
            f"{extras_instruction}\n"
            f"{style_instruction} {grounding_instruction}"
        )

        recent_history = [
            m
            for m in (state.get("history") or [])[-6:]
            if isinstance(m, dict) and str(m.get("content", "")).strip()
        ]
        history_section = ""
        if recent_history:
            formatted_hist = "\n".join(
                f"{'User' if str(m.get('role')).lower() == 'user' else 'Assistant'}: {str(m.get('content', ''))[:900]}"
                for m in recent_history
            )
            history_section = f"Recent Conversation Context:\n{formatted_hist}\n\n"

        original_query = state.get("original_query") or state["query"]
        question_block = (
            f"User Follow-up: {original_query}\nResolved Retrieval Query: {state['query']}"
            if original_query != state["query"]
            else f"Question: {state['query']}"
        )
        sources_block = (
            f"Sources:\n{xml_sources}\n\n"
            if xml_sources
            else "Sources:\n(No matching document excerpts retrieved.)\n\n"
        )
        user_prompt = (
            f"{sources_block}"
            f"{history_section}"
            f"{question_block}\n\n"
            "Provide a complete, well-structured answer with inline [id] citations:"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if on_token is not None:
            chunks: list[str] = []
            model_used: Optional[str] = None
            async for chunk in self.llm_router.astream(
                messages=messages,
                tier="smart",
                mode=state.get("mode"),
                temperature=0.1,
                max_tokens=4096,
                preferred_provider=state.get("provider"),
            ):
                model_used = chunk.model
                chunks.append(chunk.token)
                await on_token(chunk.token)
            answer = "".join(chunks).strip() or NOT_FOUND_MESSAGE
            if answer == NOT_FOUND_MESSAGE or _is_refusal(answer):
                citations = []
            return {"answer": answer, "citations": citations, "model_used": model_used}

        res = await self.llm_router.acomplete(
            messages=messages,
            tier="smart",
            mode=state.get("mode"),
            temperature=0.1,
            max_tokens=4096,
            preferred_provider=state.get("provider"),
        )
        answer = res.content.strip() or NOT_FOUND_MESSAGE
        if answer == NOT_FOUND_MESSAGE or _is_refusal(answer):
            citations = []
        return {"answer": answer, "citations": citations, "model_used": res.model}

    async def stream_chat(
        self,
        query: str,
        history: Optional[list[dict[str, str]]] = None,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        attached_doc_ids: Optional[list[str]] = None,
        mode: Optional[LLMMode] = None,
        provider: Optional[ProviderPreference] = None,
        study_mode: Literal["study", "exam", "eli5"] = "study",
        strict_grounding: bool = True,
        user_id: Optional[str] = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """
        Execute the LangGraph agent and yield SSE events:
        ('trace', ...), ('token', ...), ('citations', ...), ('done', ...).
        """
        import asyncio

        event_queue: asyncio.Queue[Optional[tuple[str, dict[str, Any]]]] = asyncio.Queue()

        async def on_token(token: str) -> None:
            await event_queue.put(("token", {"token": token}))

        normalized_history = [
            {
                "role": str(m.get("role", "user")).strip().lower(),
                "content": str(m.get("content", "")).strip(),
            }
            for m in (history or [])[-6:]
            if isinstance(m, dict) and str(m.get("content", "")).strip()
        ]

        initial_state: AgentState = {
            "user_id": user_id,
            "query": query,
            "original_query": query,
            "history": normalized_history,
            "contextualized": False,
            "allow_external": not strict_grounding,
            "requested_subject": subject,
            "target_subject": None,
            "doc_id": doc_id,
            "attached_doc_ids": list(attached_doc_ids or []),
            "mode": mode,
            "provider": provider,
            "study_mode": study_mode,
            "strict_grounding": strict_grounding,
            "full_doc_mode": False,
            "two_hop_concepts": [],
            "sub_queries": [],
            "candidates": [],
            "passages": [],
            "is_relevant": False,
            "grader_reason": "",
            "retry_count": 0,
            "answer": "",
            "citations": [],
            "model_used": None,
        }

        final_state: dict[str, Any] = dict(initial_state)

        async def _runner() -> None:
            try:
                async for update in self.graph.astream(
                    initial_state,
                    config={"configurable": {"on_token": on_token}},
                    stream_mode="updates",
                ):
                    for node_name, node_output in update.items():
                        if isinstance(node_output, dict):
                            final_state.update(node_output)
                        if node_name == "contextualize_query" and not normalized_history:
                            continue
                        await event_queue.put(
                            ("trace", self._summarize_trace(node_name, final_state))
                        )

                await event_queue.put(
                    ("citations", {"citations": final_state.get("citations", [])})
                )
                await event_queue.put(
                    (
                        "done",
                        {
                            "answer": final_state.get("answer", ""),
                            "model": final_state.get("model_used"),
                            "retries": final_state.get("retry_count", 0),
                            "target_subject": final_state.get("target_subject"),
                        },
                    )
                )
            except Exception as exc:
                logger.exception("Agent stream failed")
                safe_detail = format_friendly_llm_error(
                    exc,
                    secrets=(
                        getattr(self.llm_router, "groq_api_key", None),
                        getattr(self.llm_router, "gemini_api_key", None),
                    ),
                )
                await event_queue.put(("error", {"detail": safe_detail}))
            finally:
                await event_queue.put(None)

        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await event_queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()
            try:
                await task
            except BaseException:
                pass

    @staticmethod
    def _summarize_trace(node_name: str, state: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"node": node_name}
        if node_name == "contextualize_query":
            payload["contextualized"] = bool(state.get("contextualized"))
            payload["allow_external"] = bool(state.get("allow_external"))
            if state.get("contextualized"):
                payload["rewritten_query"] = state.get("query", "")[:240]
        elif node_name == "subject_router":
            payload["target_subject"] = state.get("target_subject") or "all"
        elif node_name == "full_doc_loader":
            payload["passages_count"] = len(state.get("passages", []))
            payload["fast_full_doc"] = True
        elif node_name == "two_hop_retriever":
            payload["passages_count"] = len(state.get("passages", []))
            payload["concepts"] = state.get("two_hop_concepts", [])
        elif node_name == "query_decomposer":
            payload["sub_queries"] = state.get("sub_queries", [])
        elif node_name == "hybrid_retriever":
            payload["candidates_count"] = len(state.get("candidates", []))
        elif node_name == "reranker":
            payload["passages_count"] = len(state.get("passages", []))
        elif node_name == "crag_grader":
            payload["is_relevant"] = state.get("is_relevant", False)
            payload["reason"] = state.get("grader_reason", "")
        elif node_name == "query_rewriter":
            payload["retry_count"] = state.get("retry_count", 0)
            payload["rewritten_queries"] = state.get("sub_queries", [])
        elif node_name == "grounded_synthesizer":
            payload["model"] = state.get("model_used")
            payload["citations_count"] = len(state.get("citations", []))
        return payload
