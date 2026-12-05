from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from app.db.sqlite_store import SQLiteStore
from app.ingestion.indexer import HybridSearchResult

logger = logging.getLogger(__name__)


class RerankerScorer(Protocol):
    """Protocol for cross-encoder query-passage relevance scoring."""

    model_name: str

    def warmup(self) -> None:
        self._load()

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class LocalCrossEncoderScorer:
    """
    Cross-encoder scorer supporting cached BAAI/bge-reranker-v2-m3 or
    jinaai/jina-reranker-v2-base-multilingual without re-downloading if already cached,
    and falling back to a lightweight local ONNX reranker when not yet cached.
    """

    _HEAVY_FASTEMBED = "jinaai/jina-reranker-v2-base-multilingual"
    _LIGHT_FASTEMBED = "Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._backend = None
        self._backend_type: Optional[str] = None

    def _load(self) -> None:
        if self._backend is not None:
            return

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        supported = {
            m["model"].lower(): m["model"]
            for m in TextCrossEncoder.list_supported_models()
        }

        # 1. If model is directly supported by FastEmbed, prefer local cache first
        if self.model_name.lower() in supported:
            resolved = supported[self.model_name.lower()]
            try:
                self._backend = TextCrossEncoder(
                    model_name=resolved,
                    local_files_only=True,
                )
                self._backend_type = "fastembed"
                logger.info("Loaded cached FastEmbed cross-encoder: %s", resolved)
                return
            except Exception:
                logger.info("Loading FastEmbed cross-encoder: %s", resolved)
                self._backend = TextCrossEncoder(model_name=resolved)
                self._backend_type = "fastembed"
                return

        # 2. Try cached sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3)
        try:
            from sentence_transformers import CrossEncoder

            self._backend = CrossEncoder(self.model_name, local_files_only=True)
            self._backend_type = "sentence_transformers"
            logger.info("Loaded cached SentenceTransformer CrossEncoder: %s", self.model_name)
            return
        except Exception:
            pass

        # 3. Try cached heavy FastEmbed ONNX model without triggering a 1.13GB download
        try:
            self._backend = TextCrossEncoder(
                model_name=self._HEAVY_FASTEMBED,
                local_files_only=True,
            )
            self._backend_type = "fastembed"
            logger.info("Loaded cached FastEmbed cross-encoder: %s", self._HEAVY_FASTEMBED)
            return
        except Exception:
            logger.info(
                "Cached '%s' not found; using lightweight FastEmbed '%s' instead of 1.13GB download.",
                self._HEAVY_FASTEMBED,
                self._LIGHT_FASTEMBED,
            )

        # 4. Lightweight FastEmbed ONNX fallback (~80MB)
        try:
            self._backend = TextCrossEncoder(
                model_name=self._LIGHT_FASTEMBED,
                local_files_only=True,
            )
        except Exception:
            self._backend = TextCrossEncoder(model_name=self._LIGHT_FASTEMBED)
        self._backend_type = "fastembed"

    def warmup(self) -> None:
        self._load()

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        self._load()
        if self._backend_type == "fastembed":
            return [float(s) for s in self._backend.rerank(query, list(documents))]
        pairs = [(query, doc) for doc in documents]
        scores = self._backend.predict(pairs)
        return [float(s) for s in scores]


@dataclass
class RerankedPassage:
    """Winning reranked child chunk hydrated with its full SQLite parent chunk."""

    child_id: str
    parent_id: str
    doc_id: str
    subject: str
    file_name: str
    page_number: int
    page_numbers: list[int]
    section_heading: str
    rerank_score: float
    rrf_score: float
    child_text: str
    parent_text: str


class CrossEncoderReranker:
    """
    Reranks up to top-15 hybrid candidates down to top-8 passages and hydrates full
    parent chunks from SQLite while preserving exact citation metadata.
    """

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        enable_reranker: bool = False,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        scorer: Optional[RerankerScorer] = None,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.enable_reranker = enable_reranker
        self.model_name = model_name
        self.scorer: RerankerScorer = scorer or LocalCrossEncoderScorer(model_name=model_name)

    def warmup(self) -> None:
        if not self.enable_reranker:
            return
        warmup_fn = getattr(self.scorer, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()

    def rerank(
        self,
        query: str,
        candidates: Sequence[HybridSearchResult],
        top_k: int = 8,
        max_candidates: int = 15,
        user_id: Optional[str] = None,
    ) -> list[RerankedPassage]:
        if not candidates:
            return []

        limited = list(candidates[:max_candidates])

        if self.enable_reranker:
            try:
                scores = self.scorer.score(query, [c.child_text for c in limited])
                scored_pairs = sorted(
                    zip(limited, scores),
                    key=lambda pair: (pair[1], pair[0].rrf_score),
                    reverse=True,
                )
            except Exception as exc:
                logger.warning("Reranker failed (%s); falling back to RRF ranking.", exc)
                scored_pairs = [(c, c.rrf_score) for c in limited]
        else:
            scored_pairs = [(c, c.rrf_score) for c in limited]

        # Deduplicate by parent_id while keeping highest-scoring child chunk per parent
        selected: list[tuple[HybridSearchResult, float]] = []
        seen_parents: set[str] = set()
        for candidate, score in scored_pairs:
            if candidate.parent_id in seen_parents:
                continue
            seen_parents.add(candidate.parent_id)
            selected.append((candidate, float(score)))
            if len(selected) >= top_k:
                break

        parent_ids = [cand.parent_id for cand, _ in selected]
        parent_map = self.sqlite_store.get_parent_chunks_by_ids(
            parent_ids, user_id=user_id
        )

        passages: list[RerankedPassage] = []
        for cand, score in selected:
            parent = parent_map.get(cand.parent_id)
            passages.append(
                RerankedPassage(
                    child_id=cand.child_id,
                    parent_id=cand.parent_id,
                    doc_id=parent.doc_id if parent else cand.doc_id,
                    subject=parent.subject if parent else cand.subject,
                    file_name=parent.file_name if parent else cand.file_name,
                    page_number=parent.page_number if parent else cand.page_number,
                    page_numbers=parent.page_numbers if parent else cand.page_numbers,
                    section_heading=parent.heading if parent else cand.heading,
                    rerank_score=round(score, 6),
                    rrf_score=cand.rrf_score,
                    child_text=cand.child_text,
                    parent_text=parent.content if parent else cand.parent_text,
                )
            )
        return passages

    async def rerank_with_llm(
        self,
        *,
        query: str,
        candidates: Sequence[HybridSearchResult],
        llm_router: Any,
        top_k: int = 8,
        max_candidates: int = 12,
        user_id: Optional[str] = None,
        timeout_s: float = 2.5,
    ) -> list[RerankedPassage]:
        """
        Lightweight ~0.4s listwise LLM rerank via Groq fast model when local CPU ONNX
        cross-encoder is disabled. Falls back transparently to RRF order on any timeout/error.
        """
        if not candidates:
            return []

        limited = list(candidates[:max_candidates])
        ordered = list(limited)

        if len(limited) > 1:
            preview_lines = [
                f"[{idx}] ({c.file_name} p.{c.page_number}): {c.child_text[:240].replace(chr(10), ' ')}"
                for idx, c in enumerate(limited)
            ]
            prompt = (
                "Rank these candidate snippets from most relevant to least relevant for answering the question.\n"
                f"Question: {query}\n\n"
                + "\n".join(preview_lines)
                + '\n\nRespond strictly with a JSON array of 0-based indices, e.g. [2, 0, 1].'
            )
            try:
                res = await asyncio.wait_for(
                    llm_router.acomplete(
                        messages=[
                            {"role": "system", "content": "You rank candidate passages by relevance."},
                            {"role": "user", "content": prompt},
                        ],
                        tier="fast",
                        mode="cloud",
                        temperature=0.0,
                        max_tokens=100,
                        preferred_provider="groq",
                    ),
                    timeout=timeout_s,
                )
                match = re.search(r"\[[^\]]*\]", res.content)
                if match:
                    idxs = json.loads(match.group(0))
                    if isinstance(idxs, list):
                        chosen: list[HybridSearchResult] = []
                        seen: set[int] = set()
                        for raw_i in idxs:
                            if isinstance(raw_i, int) and 0 <= raw_i < len(limited) and raw_i not in seen:
                                seen.add(raw_i)
                                chosen.append(limited[raw_i])
                        for i, cand in enumerate(limited):
                            if i not in seen:
                                chosen.append(cand)
                        ordered = chosen
            except Exception as exc:
                logger.debug("Fast LLM listwise rerank fell back to RRF (%s)", exc)

        selected: list[tuple[HybridSearchResult, float]] = []
        seen_parents: set[str] = set()
        for rank_idx, candidate in enumerate(ordered):
            if candidate.parent_id in seen_parents:
                continue
            seen_parents.add(candidate.parent_id)
            score = max(candidate.rrf_score, 1.0 / (rank_idx + 1))
            selected.append((candidate, float(score)))
            if len(selected) >= top_k:
                break

        parent_ids = [cand.parent_id for cand, _ in selected]
        parent_map = self.sqlite_store.get_parent_chunks_by_ids(parent_ids, user_id=user_id)

        passages: list[RerankedPassage] = []
        for cand, score in selected:
            parent = parent_map.get(cand.parent_id)
            passages.append(
                RerankedPassage(
                    child_id=cand.child_id,
                    parent_id=cand.parent_id,
                    doc_id=parent.doc_id if parent else cand.doc_id,
                    subject=parent.subject if parent else cand.subject,
                    file_name=parent.file_name if parent else cand.file_name,
                    page_number=parent.page_number if parent else cand.page_number,
                    page_numbers=parent.page_numbers if parent else cand.page_numbers,
                    section_heading=parent.heading if parent else cand.heading,
                    rerank_score=round(score, 6),
                    rrf_score=cand.rrf_score,
                    child_text=cand.child_text,
                    parent_text=parent.content if parent else cand.parent_text,
                )
            )
        return passages
