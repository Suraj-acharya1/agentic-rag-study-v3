from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from app.agent.llm_router import sanitize_error_message
from app.db.sqlite_store import ChildChunkRecord, SQLiteStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Protocol for dense embedding providers."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedProvider:
    """Local ONNX-based dense embeddings via FastEmbed (supports BAAI/bge-m3 & nomic-embed-text)."""

    _ALIASES = {
        "bge-m3": "BAAI/bge-m3",
        "baai/bge-m3": "BAAI/bge-m3",
        "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
        "nomic-ai/nomic-embed-text-v1.5": "nomic-ai/nomic-embed-text-v1.5",
    }

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = self._ALIASES.get(model_name.lower(), model_name)
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            logger.info("Loading FastEmbed model: %s", self.model_name)
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        prepared = [
            f"search_document: {t}" if "nomic-embed-text" in self.model_name else t
            for t in texts
        ]
        return [vec.tolist() for vec in model.embed(prepared, batch_size=64)]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        prepared = (
            f"search_query: {text}" if "nomic-embed-text" in self.model_name else text
        )
        vectors = list(model.embed([prepared]))
        return vectors[0].tolist()


class OllamaEmbeddingProvider:
    """Dense embeddings served by a local Ollama instance (e.g. nomic-embed-text)."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
    ) -> None:
        self.model_name = model_name
        self.host = host.rstrip("/")
        self.timeout = timeout

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)

    def _embed_single(self, text: str) -> list[float]:
        with httpx.Client(timeout=self.timeout) as client:
            # Prefer modern /api/embed endpoint; fall back to /api/embeddings for older Ollama
            resp = client.post(
                f"{self.host}/api/embed",
                json={"model": self.model_name, "input": text},
            )
            if resp.status_code == 404:
                legacy = client.post(
                    f"{self.host}/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                )
                legacy.raise_for_status()
                return [float(x) for x in legacy.json()["embedding"]]
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings")
            if embeddings:
                return [float(x) for x in embeddings[0]]
            return [float(x) for x in data["embedding"]]


class OllamaWithFastEmbedFallbackProvider:
    """Uses Ollama when reachable for low-RAM setups, falling back to FastEmbed offline."""

    def __init__(self, model_name: str, ollama_host: str) -> None:
        self.model_name = model_name
        self._ollama = OllamaEmbeddingProvider(model_name=model_name, host=ollama_host)
        self._fastembed = FastEmbedProvider(model_name=model_name)
        self._use_fastembed = False

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self._use_fastembed:
            return self._fastembed.embed_documents(texts)
        try:
            return self._ollama.embed_documents(texts)
        except Exception as exc:
            logger.warning(
                "Ollama embedding failed (%s); falling back to FastEmbed for %s",
                exc,
                self.model_name,
            )
            self._use_fastembed = True
            return self._fastembed.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._use_fastembed:
            return self._fastembed.embed_query(text)
        try:
            return self._ollama.embed_query(text)
        except Exception as exc:
            logger.warning(
                "Ollama query embedding failed (%s); falling back to FastEmbed for %s",
                exc,
                self.model_name,
            )
            self._use_fastembed = True
            return self._fastembed.embed_query(text)


class SentenceTransformerProvider:
    """Dense embeddings via sentence-transformers (used for models like BAAI/bge-m3)."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    f"Model '{self.model_name}' requires 'sentence-transformers' (or Ollama). "
                    "Install sentence-transformers or set EMBEDDING_MODEL=nomic-embed-text."
                ) from exc
            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        vector = model.encode([text], normalize_embeddings=True)[0]
        return vector.tolist()


class BgeM3Provider:
    """Uses SentenceTransformer for BAAI/bge-m3 when installed, else Ollama 'bge-m3'."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        ollama_host: str = "http://localhost:11434",
    ) -> None:
        self.model_name = model_name
        self.ollama_host = ollama_host
        self._delegate: Optional[EmbeddingProvider] = None

    def _resolve(self) -> EmbeddingProvider:
        if self._delegate is not None:
            return self._delegate
        try:
            import sentence_transformers  # noqa: F401

            self._delegate = SentenceTransformerProvider(model_name=self.model_name)
            return self._delegate
        except ImportError:
            pass

        # Fall back to Ollama 'bge-m3' if an Ollama daemon is reachable
        ollama = OllamaEmbeddingProvider(model_name="bge-m3", host=self.ollama_host)
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.ollama_host.rstrip('/')}/api/tags")
                if resp.status_code == 200:
                    self._delegate = ollama
                    return self._delegate
        except Exception:
            pass

        raise RuntimeError(
            "Embedding model 'BAAI/bge-m3' requires either 'sentence-transformers' installed "
            "or an Ollama server running 'bge-m3'. For lightweight local ONNX embeddings without "
            "PyTorch, set EMBEDDING_MODEL=nomic-embed-text or BAAI/bge-base-en-v1.5 in .env."
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._resolve().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._resolve().embed_query(text)


class GeminiAPIEmbedder:
    """Lightweight remote dense embeddings via Google Gemini batchEmbedContents API."""

    _ENDPOINT_TEMPLATE = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "{model}:batchEmbedContents?key={api_key}"
    )

    def __init__(
        self,
        api_key: Optional[str],
        model_name: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 100,
        timeout: float = 60.0,
        max_retries: int = 5,
        base_backoff_seconds: float = 1.0,
        batch_delay_seconds: float = 0.35,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise ValueError(
                "GEMINI_API_KEY must be set when using EMBEDDING_PROVIDER=gemini."
            )
        raw_model = (model_name or "gemini-embedding-001").strip()
        if raw_model.startswith("models/"):
            raw_model = raw_model[len("models/") :]
        if not raw_model.lower().startswith("gemini"):
            raw_model = "gemini-embedding-001"

        self.api_key = clean_key
        self.model_name = raw_model
        self.output_dimensionality = output_dimensionality
        self.batch_size = min(max(1, batch_size), 100)
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.base_backoff_seconds = max(0.05, base_backoff_seconds)
        self.batch_delay_seconds = max(0.0, batch_delay_seconds)

    def _sanitize_error(self, raw: object) -> str:
        return sanitize_error_message(raw, secrets=(self.api_key,))

    @staticmethod
    def _parse_retry_after(resp: object) -> Optional[float]:
        headers = getattr(resp, "headers", None)
        if not headers:
            return None
        val = headers.get("retry-after") or headers.get("Retry-After")
        if val is None:
            return None
        try:
            parsed = float(val)
            return parsed if parsed >= 0 else None
        except (TypeError, ValueError):
            return None

    def _post_batch_with_retry(
        self,
        client: httpx.Client,
        url: str,
        payload: dict,
    ) -> dict:
        last_error_msg = "Gemini embedding request failed."
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(url, json=payload)
                status_code = getattr(resp, "status_code", 200)
                if status_code in (429, 500, 502, 503, 504):
                    body_preview = ""
                    try:
                        body_preview = str(getattr(resp, "text", "") or "")[:200]
                    except Exception:
                        body_preview = ""
                    last_error_msg = self._sanitize_error(
                        f"Gemini embeddings HTTP {status_code}: {body_preview}".strip()
                    )
                    if attempt < self.max_retries:
                        retry_after = self._parse_retry_after(resp)
                        delay = (
                            retry_after
                            if retry_after is not None
                            else self.base_backoff_seconds * (2**attempt)
                            + random.uniform(0.0, 0.25)
                        )
                        logger.warning(
                            "Gemini embedding transient HTTP %s (attempt %d/%d); retrying in %.2fs",
                            status_code,
                            attempt + 1,
                            self.max_retries + 1,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise RuntimeError(last_error_msg)

                if status_code >= 400:
                    body_preview = str(getattr(resp, "text", "") or "")[:200]
                    raise RuntimeError(
                        self._sanitize_error(
                            f"Gemini embeddings HTTP {status_code}: {body_preview}".strip()
                        )
                    )

                if not hasattr(resp, "status_code"):
                    resp.raise_for_status()
                return resp.json()
            except RuntimeError:
                raise
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else 500
                last_error_msg = self._sanitize_error(
                    f"Gemini embeddings HTTP {status_code}"
                )
                if status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = self.base_backoff_seconds * (2**attempt) + random.uniform(
                        0.0, 0.25
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(last_error_msg) from None
            except httpx.TransportError as exc:
                last_error_msg = self._sanitize_error(
                    f"Gemini embeddings network error: {exc}"
                )
                if attempt < self.max_retries:
                    delay = self.base_backoff_seconds * (2**attempt) + random.uniform(
                        0.0, 0.25
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(last_error_msg) from None
            except Exception as exc:
                raise RuntimeError(
                    self._sanitize_error(f"Gemini embeddings failed: {exc}")
                ) from None

        raise RuntimeError(last_error_msg)

    def _batch_embed(
        self,
        texts: Sequence[str],
        task_type: str,
    ) -> list[list[float]]:
        if not texts:
            return []
        url = self._ENDPOINT_TEMPLATE.format(
            model=self.model_name,
            api_key=self.api_key,
        )
        all_vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for batch_idx, start in enumerate(range(0, len(texts), self.batch_size)):
                if batch_idx > 0 and self.batch_delay_seconds > 0:
                    time.sleep(self.batch_delay_seconds)
                chunk = texts[start : start + self.batch_size]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{self.model_name}",
                            "content": {"parts": [{"text": text if text else " "}]},
                            "taskType": task_type,
                            "outputDimensionality": self.output_dimensionality,
                        }
                        for text in chunk
                    ]
                }
                data = self._post_batch_with_retry(client, url, payload)
                embeddings = data.get("embeddings", [])
                if len(embeddings) != len(chunk):
                    raise RuntimeError(
                        f"Gemini batchEmbedContents returned {len(embeddings)} vectors for {len(chunk)} texts."
                    )
                for item in embeddings:
                    all_vectors.append([float(v) for v in item["values"]])
        return all_vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._batch_embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        vectors = self._batch_embed([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]


def create_embedding_provider(
    embedding_model: str,
    ollama_host: str = "http://localhost:11434",
    embedding_provider: str = "local",
    gemini_api_key: Optional[str] = None,
    max_retries: int = 5,
    batch_delay_seconds: float = 0.35,
) -> EmbeddingProvider:
    """Select an embedding provider based on EMBEDDING_PROVIDER and EMBEDDING_MODEL."""
    normalized_provider = (embedding_provider or "local").strip().lower()
    normalized = (embedding_model or "BAAI/bge-m3").strip()
    lower = normalized.lower()

    if (
        normalized_provider == "gemini"
        or lower.startswith("gemini")
        or lower.startswith("models/gemini")
    ):
        model_id = (
            normalized
            if lower.startswith("gemini") or lower.startswith("models/gemini")
            else "gemini-embedding-001"
        )
        return GeminiAPIEmbedder(
            api_key=gemini_api_key,
            model_name=model_id,
            max_retries=max_retries,
            batch_delay_seconds=batch_delay_seconds,
        )
    if normalized_provider != "local":
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER '{embedding_provider}'. Expected 'local' or 'gemini'."
        )

    if lower.startswith("ollama:"):
        model = normalized.split(":", 1)[1].strip()
        return OllamaEmbeddingProvider(model_name=model, host=ollama_host)
    if lower == "nomic-embed-text":
        return OllamaWithFastEmbedFallbackProvider(
            model_name="nomic-embed-text",
            ollama_host=ollama_host,
        )
    if lower in {"baai/bge-m3", "bge-m3"}:
        return BgeM3Provider(model_name="BAAI/bge-m3", ollama_host=ollama_host)
    return FastEmbedProvider(model_name=normalized)


@dataclass
class HybridSearchResult:
    """Single ranked hybrid search result hydrated with parent chunk context."""

    child_id: str
    parent_id: str
    doc_id: str
    subject: str
    file_name: str
    page_number: int
    page_numbers: list[int]
    heading: str
    rrf_score: float
    dense_score: Optional[float]
    bm25_score: Optional[float]
    dense_rank: Optional[int]
    bm25_rank: Optional[int]
    child_text: str
    parent_text: str


class HybridIndexer:
    """
    Hybrid dense + BM25 sparse indexer backed by Qdrant (local or cloud) and SQLite.

    - Dense search: QdrantClient(path=...) in local mode or QdrantClient(url=..., api_key=...)
      in cloud mode, using cosine similarity and payload filters.
    - Sparse search: BM25Okapi over SQLite-stored child chunks with subject/doc_id pre-filtering.
    - Fusion: Reciprocal Rank Fusion (RRF) with configurable k (default 60).
    """

    def __init__(
        self,
        qdrant_path: Optional[Path | str] = None,
        sqlite_store: Optional[SQLiteStore] = None,
        embedder: Optional[EmbeddingProvider] = None,
        collection_name: str = "rag_child_chunks",
        rrf_k: int = 60,
        qdrant_mode: str = "local",
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        min_dense_score: float = 0.0,
    ) -> None:
        if sqlite_store is None:
            raise ValueError("sqlite_store is required.")
        if embedder is None:
            raise ValueError("embedder is required.")

        normalized_mode = (qdrant_mode or "local").strip().lower()
        if normalized_mode not in {"local", "cloud"}:
            raise ValueError(
                f"Unsupported QDRANT_MODE '{qdrant_mode}'. Expected 'local' or 'cloud'."
            )

        self.qdrant_mode = normalized_mode
        self.sqlite_store = sqlite_store
        self.embedder = embedder
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self._payload_indexes_ensured = False
        self._qdrant_lock = threading.RLock()
        # Dense-only hits scoring below this cosine similarity are dropped (0 disables).
        self.min_dense_score = float(min_dense_score or 0.0)
        # Per-scope BM25 index cache; rebuilt only when the corpus changes (see _bm25_search).
        self._bm25_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._bm25_cache_max = 32
        self._bm25_cache_ttl_s = 300.0
        self._corpus_version = 0
        self._bm25_lock = threading.Lock()

        if self.qdrant_mode == "cloud":
            clean_url = (qdrant_url or "").strip()
            if not clean_url:
                raise ValueError(
                    "QDRANT_URL must be configured when QDRANT_MODE=cloud."
                )
            clean_key = (qdrant_api_key or "").strip() or None
            self.qdrant_path: Optional[Path] = None
            self.client = QdrantClient(url=clean_url, api_key=clean_key)
        else:
            if qdrant_path is None:
                raise ValueError(
                    "qdrant_path must be provided when QDRANT_MODE=local."
                )
            self.qdrant_path = Path(qdrant_path)
            self.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.qdrant_path))

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

    def delete_document(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Delete all indexed points belonging to `doc_id` (scoped to `user_id` when given)."""
        self._corpus_version += 1
        try:
            with self._qdrant_lock:
                if not self.client.collection_exists(self.collection_name):
                    return
                must_conditions = [FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                if user_id:
                    must_conditions.append(
                        FieldCondition(key="user_id", match=MatchValue(value=user_id))
                    )
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=FilterSelector(filter=Filter(must=must_conditions)),
                    wait=True,
                )
        finally:
            self._corpus_version += 1  # bump again after the change so concurrent reads can't cache stale data

    def rename_subject(
        self,
        old_subject: str,
        new_subject: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Update the `subject` payload field for Qdrant points matching `old_subject` and `user_id`."""
        self._corpus_version += 1
        with self._qdrant_lock:
            if not self.client.collection_exists(self.collection_name):
                return
            must_conditions = [
                FieldCondition(
                    key="subject",
                    match=MatchValue(value=old_subject),
                )
            ]
            if user_id:
                must_conditions.append(
                    FieldCondition(key="user_id", match=MatchValue(value=user_id))
                )
            self.client.set_payload(
                collection_name=self.collection_name,
                payload={"subject": new_subject},
                points=FilterSelector(filter=Filter(must=must_conditions)),
                wait=True,
            )

    def _ensure_payload_indexes(self) -> None:
        """Ensure keyword payload indexes exist in Qdrant Cloud for filtered queries/deletes."""
        if self.qdrant_mode != "cloud" or self._payload_indexes_ensured:
            return
        for field_name in ("doc_id", "subject", "user_id"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:
                logger.debug("Payload index creation skipped for %s: %s", field_name, exc)
        self._payload_indexes_ensured = True

    def _ensure_collection(self, vector_size: int) -> None:
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing_size = getattr(info.config.params.vectors, "size", None)
            if existing_size is not None and existing_size != vector_size:
                logger.warning(
                    "Qdrant collection '%s' has dimension %s, expected %s for '%s'. Recreating collection.",
                    self.collection_name,
                    existing_size,
                    vector_size,
                    self.embedder.model_name,
                )
                self.client.delete_collection(collection_name=self.collection_name)
                self._payload_indexes_ensured = False
            else:
                self._ensure_payload_indexes()
                return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        self._payload_indexes_ensured = False
        self._ensure_payload_indexes()

    def index_children(
        self,
        children: Sequence[ChildChunkRecord],
        user_id: Optional[str] = None,
    ) -> int:
        """Embed and upsert child chunks into local/cloud Qdrant tagged with user_id."""
        if not children:
            return 0

        texts = [c.content for c in children]
        vectors = self.embedder.embed_documents(texts)
        if not vectors:
            return 0

        with self._qdrant_lock:
            self._ensure_collection(len(vectors[0]))

            points = [
                PointStruct(
                    id=child.child_id,
                    vector=vector,
                    payload={
                        "child_id": child.child_id,
                        "parent_id": child.parent_id,
                        "doc_id": child.doc_id,
                        "user_id": user_id or child.user_id,
                        "subject": child.subject,
                        "file_name": child.file_name,
                        "page_number": child.page_number,
                        "page_numbers": child.page_numbers,
                        "heading": child.heading,
                        "content": child.content,
                        "token_count": child.token_count,
                    },
                )
                for child, vector in zip(children, vectors)
            ]

            batch_size = 128
            for start in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,
                )
            return len(points)

    def search_bm25_only(
        self,
        query: str,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        top_k: int = 5,
        user_id: Optional[str] = None,
    ) -> list[HybridSearchResult]:
        """Instant <50ms SQLite BM25 fallback while vector indexing finishes or times out."""
        clean_query = query.strip()
        if not clean_query:
            return []
        if subject is not None and (not subject.strip() or subject.strip().lower() == "all"):
            subject = None
        candidate_limit = max(top_k * 4, 25)
        bm25_hits, chunk_lookup = self._bm25_search(
            query=clean_query,
            subject=subject,
            doc_id=doc_id,
            limit=candidate_limit,
            user_id=user_id,
        )
        if not bm25_hits:
            return []
        parent_ids = [chunk_lookup[cid].parent_id for cid, _ in bm25_hits[:top_k] if cid in chunk_lookup]
        parent_map = self.sqlite_store.get_parent_chunks_by_ids(parent_ids, user_id=user_id)
        results: list[HybridSearchResult] = []
        for rank, (cid, b_score) in enumerate(bm25_hits[:top_k], start=1):
            chunk = chunk_lookup.get(cid)
            if chunk is None:
                continue
            parent_record = parent_map.get(chunk.parent_id)
            results.append(
                HybridSearchResult(
                    child_id=cid,
                    parent_id=chunk.parent_id,
                    doc_id=chunk.doc_id,
                    subject=chunk.subject,
                    file_name=chunk.file_name,
                    page_number=chunk.page_number,
                    page_numbers=chunk.page_numbers,
                    heading=chunk.heading,
                    rrf_score=round(1.0 / (self.rrf_k + rank), 6),
                    dense_score=None,
                    bm25_score=round(b_score, 6),
                    dense_rank=None,
                    bm25_rank=rank,
                    child_text=chunk.content,
                    parent_text=parent_record.content if parent_record else chunk.content,
                )
            )
        return results

    def search(
        self,
        query: str,
        subject: Optional[str] = None,
        doc_id: Optional[str] = None,
        top_k: int = 5,
        user_id: Optional[str] = None,
    ) -> list[HybridSearchResult]:
        """Run hybrid dense + BM25 search with Reciprocal Rank Fusion and parent hydration."""
        clean_query = query.strip()
        if not clean_query:
            return []
        if subject is not None and (not subject.strip() or subject.strip().lower() == "all"):
            subject = None

        candidate_limit = max(top_k * 4, 25)
        try:
            dense_hits = self._dense_search(
                query=clean_query,
                subject=subject,
                doc_id=doc_id,
                limit=candidate_limit,
                user_id=user_id,
            )
        except Exception as exc:
            logger.warning("Dense search skipped (%s); using instant BM25.", exc)
            dense_hits = []
        bm25_hits, chunk_lookup = self._bm25_search(
            query=clean_query,
            subject=subject,
            doc_id=doc_id,
            limit=candidate_limit,
            user_id=user_id,
        )

        if self.min_dense_score > 0.0 and dense_hits:
            # Drop dense hits that are not similar enough, unless BM25 also matched them.
            bm25_ids = {cid for cid, _ in bm25_hits}
            dense_hits = [
                h for h in dense_hits if h[1] >= self.min_dense_score or h[0] in bm25_ids
            ]

        if not dense_hits and not bm25_hits:
            return []

        rrf_scores: dict[str, float] = {}
        dense_meta: dict[str, tuple[int, float, dict]] = {}
        bm25_meta: dict[str, tuple[int, float]] = {}

        for rank, (child_id, score, payload) in enumerate(dense_hits, start=1):
            rrf_scores[child_id] = rrf_scores.get(child_id, 0.0) + 1.0 / (self.rrf_k + rank)
            dense_meta[child_id] = (rank, score, payload)

        for rank, (child_id, score) in enumerate(bm25_hits, start=1):
            rrf_scores[child_id] = rrf_scores.get(child_id, 0.0) + 1.0 / (self.rrf_k + rank)
            bm25_meta[child_id] = (rank, score)

        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (
                rrf_scores[cid],
                dense_meta.get(cid, (0, -1.0, {}))[1],
                bm25_meta.get(cid, (0, -1.0))[1],
            ),
            reverse=True,
        )[:top_k]

        parent_ids: list[str] = []
        for cid in ranked_ids:
            if cid in chunk_lookup:
                parent_ids.append(chunk_lookup[cid].parent_id)
            elif cid in dense_meta:
                parent_ids.append(str(dense_meta[cid][2]["parent_id"]))

        parent_map = self.sqlite_store.get_parent_chunks_by_ids(
            parent_ids, user_id=user_id
        )

        results: list[HybridSearchResult] = []
        for cid in ranked_ids:
            chunk = chunk_lookup.get(cid)
            d_rank, d_score, payload = dense_meta.get(cid, (None, None, {}))
            b_rank, b_score = bm25_meta.get(cid, (None, None))

            if chunk is not None:
                parent_id = chunk.parent_id
                doc_val = chunk.doc_id
                subject_val = chunk.subject
                file_val = chunk.file_name
                page_val = chunk.page_number
                pages_val = chunk.page_numbers
                heading_val = chunk.heading
                child_text = chunk.content
            else:
                parent_id = str(payload["parent_id"])
                doc_val = str(payload["doc_id"])
                subject_val = str(payload["subject"])
                file_val = str(payload["file_name"])
                page_val = int(payload["page_number"])
                pages_val = [int(p) for p in payload.get("page_numbers", [page_val])]
                heading_val = str(payload.get("heading", "General"))
                child_text = str(payload.get("content", ""))

            parent_record = parent_map.get(parent_id)
            parent_text = parent_record.content if parent_record else child_text

            results.append(
                HybridSearchResult(
                    child_id=cid,
                    parent_id=parent_id,
                    doc_id=doc_val,
                    subject=subject_val,
                    file_name=file_val,
                    page_number=page_val,
                    page_numbers=pages_val,
                    heading=heading_val,
                    rrf_score=round(rrf_scores[cid], 6),
                    dense_score=round(d_score, 6) if d_score is not None else None,
                    bm25_score=round(b_score, 6) if b_score is not None else None,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                    child_text=child_text,
                    parent_text=parent_text,
                )
            )

        return results

    def _dense_search(
        self,
        query: str,
        subject: Optional[str],
        doc_id: Optional[str],
        limit: int,
        user_id: Optional[str] = None,
    ) -> list[tuple[str, float, dict]]:
        if not self.client.collection_exists(self.collection_name):
            return []

        query_filter = self._build_qdrant_filter(
            subject=subject, doc_id=doc_id, user_id=user_id
        )
        query_vector = self.embedder.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        hits: list[tuple[str, float, dict]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            if user_id and payload.get("user_id") != user_id:
                continue
            child_id = str(payload.get("child_id") or point.id)
            hits.append((child_id, float(point.score), payload))
        return hits

    def _bm25_search(
        self,
        query: str,
        subject: Optional[str],
        doc_id: Optional[str],
        limit: int,
        user_id: Optional[str] = None,
    ) -> tuple[list[tuple[str, float]], dict[str, ChildChunkRecord]]:
        query_tokens = self._tokenize(query)

        # Reuse the BM25 index across queries. It is rebuilt when the user's chunk count or
        # the indexer's corpus version changes (upload/delete/rename), or after the TTL.
        cache_key = (user_id, (subject or "").lower(), doc_id)
        try:
            fingerprint = (self.sqlite_store.count_child_chunks(user_id), self._corpus_version)
        except Exception:
            fingerprint = None
        entry = None
        now = time.monotonic()
        with self._bm25_lock:
            cached = self._bm25_cache.get(cache_key)
            if (
                cached is not None
                and fingerprint is not None
                and cached[0] == fingerprint
                and now - cached[1] < self._bm25_cache_ttl_s
            ):
                self._bm25_cache.move_to_end(cache_key)
                entry = cached
        if entry is None:
            chunks = self.sqlite_store.list_child_chunks(
                subject=subject, doc_id=doc_id, user_id=user_id
            )
            bm25_index = (
                BM25Okapi([self._tokenize(c.content) for c in chunks]) if chunks else None
            )
            entry = (fingerprint, now, chunks, bm25_index)
            if fingerprint is not None:
                with self._bm25_lock:
                    self._bm25_cache[cache_key] = entry
                    self._bm25_cache.move_to_end(cache_key)
                    while len(self._bm25_cache) > self._bm25_cache_max:
                        self._bm25_cache.popitem(last=False)
        _, _, chunks, bm25 = entry
        chunk_lookup = {c.child_id: c for c in chunks}
        if not chunks or bm25 is None or not query_tokens:
            return [], chunk_lookup

        scores = bm25.get_scores(query_tokens)

        scored: list[tuple[str, float]] = []
        for chunk, raw_score in zip(chunks, scores):
            score = float(raw_score)
            if score > 0.0:
                scored.append((chunk.child_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit], chunk_lookup

    @staticmethod
    def _build_qdrant_filter(
        subject: Optional[str],
        doc_id: Optional[str],
        user_id: Optional[str] = None,
    ) -> Optional[Filter]:
        conditions: list[FieldCondition] = []
        if user_id:
            conditions.append(
                FieldCondition(key="user_id", match=MatchValue(value=user_id))
            )
        if subject:
            conditions.append(
                FieldCondition(key="subject", match=MatchValue(value=subject))
            )
        if doc_id:
            conditions.append(
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id))
            )
        if not conditions:
            return None
        return Filter(must=conditions)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())
