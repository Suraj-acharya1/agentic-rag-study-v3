from __future__ import annotations
import os
from app.db.supabase_storage import SupabaseStorageClient

import asyncio
import json
import logging
import math
import hashlib
import re
import secrets
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, get_args, get_origin

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address


def _patch_pydantic_py390_literal() -> None:
    """
    Python 3.9.0 does not flatten nested typing.Literal[Literal[...], ...] forms,
    which breaks Pydantic's GenerateJsonSchema.build_schema_type_to_method().
    """
    if sys.version_info[:3] != (3, 9, 0):
        return
    import pydantic.json_schema as _pjs

    raw = getattr(_pjs, "CoreSchemaOrFieldType", None)
    if raw is None:
        return

    flat_args: list[Any] = []

    def _collect(tp: Any) -> None:
        if get_origin(tp) is Literal:
            for arg in get_args(tp):
                _collect(arg)
        else:
            flat_args.append(tp)

    _collect(raw)
    if flat_args:
        _pjs.CoreSchemaOrFieldType = Literal.__getitem__(tuple(flat_args))  # type: ignore[attr-defined]


_patch_pydantic_py390_literal()

from app.agent.flashcards import (
    DifficultyLevel,
    generate_flashcards_and_links,
    generate_quiz,
    grade_quiz,
)
from app.agent.graph import NOT_FOUND_MESSAGE, AgenticRAGGraph
logger = logging.getLogger(__name__)

from app.auth import (
    SESSION_COOKIE_NAME,
    AuthUser,
    QdrantUserStore,
    create_access_token,
    extract_display_name,
    generate_reset_otp,
    get_current_user,
    hash_password,
    hash_reset_code,
    normalize_email,
    resolve_jwt_secret,
    send_password_reset_email,
    verify_password,
    verify_reset_code,
)
from app.agent.llm_router import (
    LLMMode,
    LLMRouter,
    ProviderPreference,
    has_request_byok_keys,
    reset_request_byok_keys,
    set_request_byok_keys,
    _is_configured_key,
    sanitize_error_message,
)
from app.config import Settings
from app.db.sqlite_store import SQLiteStore
from app.ingestion.chunker import PagePinnedChunker
from app.ingestion.indexer import (
    EmbeddingProvider,
    GeminiAPIEmbedder,
    HybridIndexer,
    create_embedding_provider,
)
from app.ingestion.parser import (
    MIME_BY_EXTENSION,
    SUPPORTED_EXTENSIONS,
    FileSizeLimitError,
    PDFPageLimitError,
    PDFParser,
    UnsupportedFileTypeError,
)
from app.retrieval.reranker import CrossEncoderReranker, RerankerScorer


class UploadResponse(BaseModel):
    doc_id: str
    file_name: str
    subject: str
    page_count: int
    parent_chunks_count: int
    child_chunks_count: int
    scanned_pages: List[int]
    ocr_pages: List[int]
    warnings: List[str]
    ready_for_chat: bool = True
    indexed_vectors: bool = True
    status: str = "ready_bm25"


class DocumentItem(BaseModel):
    doc_id: str
    file_name: str
    subject: str
    page_count: int
    scanned_pages: List[int]
    ocr_pages: List[int]
    warnings: List[str]
    created_at: str
    ready_for_chat: bool = True
    indexed_vectors: bool = True
    status: str = "ready_bm25"


class SearchTestRequest(BaseModel):
    query: str = Field(..., min_length=1)
    subject: Optional[str] = None
    doc_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResultItem(BaseModel):
    child_id: str
    parent_id: str
    doc_id: str
    subject: str
    file_name: str
    page_number: int
    page_numbers: List[int]
    heading: str
    rrf_score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    child_text: str
    parent_text: str


class SearchTestResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResultItem]


_DUMMY_PASSWORD_HASH = hash_password("dummy-password-for-timing-only")

_INDEX_HEADER_RE = re.compile(r"^\[[^\]\n]*\|[^\]\n]*Page \d+[^\]\n]*\]\n?")


def _strip_index_header(text: str) -> str:
    """Remove the retrieval-only `[Subject | file | Page n | Heading]` prefix from display text."""
    return _INDEX_HEADER_RE.sub("", text or "", count=1)


MAX_CHAT_MESSAGE_CHARS = 4000
MAX_HISTORY_MESSAGES = 40
MAX_HISTORY_CONTENT_CHARS = 8000


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_CHAT_MESSAGE_CHARS)
    history: List[HistoryMessage] = Field(default_factory=list)
    conversation_id: Optional[str] = None
    subject: Optional[str] = None
    doc_id: Optional[str] = None
    attached_doc_ids: List[str] = Field(default_factory=list)
    mode: Optional[LLMMode] = None
    provider: Optional[ProviderPreference] = None
    study_mode: Literal["study", "exam", "eli5"] = "study"
    strict_grounding: bool = True

    @field_validator("history")
    @classmethod
    def _trim_history(cls, value: List[HistoryMessage]) -> List[HistoryMessage]:
        # Keep only the most recent turns and shorten very long ones. Long assistant answers are
        # sent back as history by the UI, so rejecting them would break the next question.
        return [
            m
            if len(m.content) <= MAX_HISTORY_CONTENT_CHARS
            else HistoryMessage(role=m.role, content=m.content[:MAX_HISTORY_CONTENT_CHARS])
            for m in value[-MAX_HISTORY_MESSAGES:]
        ]

    @field_validator("attached_doc_ids")
    @classmethod
    def _cap_attached_docs(cls, value: List[str]) -> List[str]:
        return value[:50]


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=6, max_length=128)
    remember_me: bool = True


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


class ResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    code: str = Field(..., min_length=6, max_length=12)
    new_password: str = Field(..., min_length=6, max_length=128)


class AuthUserResponse(BaseModel):
    user_id: str
    email: str
    display_name: str
    created_at: str = ""


class AuthSessionResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthUserResponse


class SubjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    pinned: bool = False


class ConversationCreateRequest(BaseModel):
    conversation_id: Optional[str] = None
    title: str = Field(..., min_length=1, max_length=200)
    subject: Optional[str] = None


class ConversationPatchRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None


class StudyActivityRequest(BaseModel):
    activity_type: Literal[
        "flashcard_got_it",
        "flashcard_review_again",
        "quiz",
        "chat",
        "upload",
    ]
    subject: Optional[str] = None
    topic: Optional[str] = None
    score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    conversation_id: Optional[str] = None
    message_id: Optional[str] = None
    query: str = Field(..., min_length=1)
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    answer: str = Field(..., min_length=1)
    rating: int = Field(..., ge=-1, le=1)
    citation_confidence: Optional[float] = None
    grounded: bool = True


class UploadJobResponse(BaseModel):
    job_id: str
    doc_id: str
    file_name: str
    subject: str
    status: Literal[
        "queued",
        "parsing",
        "chunking",
        "ready_bm25",
        "ready_for_chat",
        "indexing",
        "completed",
        "failed",
    ]
    stage: str
    progress: int
    ready_for_chat: bool = False
    indexed_vectors: bool = False
    result: Optional[UploadResponse] = None
    error: Optional[str] = None


class SubjectCountItem(BaseModel):
    subject: str
    document_count: int
    total_pages: int
    chat_count: int = 0
    pinned: bool = False


class DocumentPageItem(BaseModel):
    page_number: int
    heading: str
    content: str


class DocumentPagesResponse(BaseModel):
    doc_id: str
    file_name: str
    subject: str
    page_count: int
    pages: List[DocumentPageItem]


MAX_SHARE_MESSAGES = 200
MAX_SHARE_BYTES = 256 * 1024
MAX_SHARES_PER_USER = 100


class ShareCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    subject: Optional[str] = Field(default=None, max_length=120)
    messages: List[Dict[str, Any]] = Field(default_factory=list, max_length=MAX_SHARE_MESSAGES)
    expires_in_days: Optional[int] = Field(default=None, ge=1, le=365)


class ShareResponse(BaseModel):
    share_id: str
    title: str
    subject: Optional[str] = None
    messages: List[Dict[str, Any]]
    created_at: str
    expires_at: Optional[str] = None


class ShareSummary(BaseModel):
    share_id: str
    title: str
    subject: Optional[str] = None
    created_at: str
    expires_at: Optional[str] = None


class DeleteDocumentResponse(BaseModel):
    status: str
    doc_id: str
    file_name: str


class RenameSubjectRequest(BaseModel):
    old_subject: str = Field(..., min_length=1)
    new_subject: str = Field(..., min_length=1)


class RenameSubjectResponse(BaseModel):
    status: str
    old_subject: str
    new_subject: str
    updated_documents: int



class SavedCitationRequest(BaseModel):
    id: Optional[str] = None
    doc_id: str
    file_name: str
    subject: str = "General"
    page_number: int = 1
    page_numbers: List[int] = Field(default_factory=list)
    section_heading: str = ""
    parent_id: str = ""
    child_id: str = ""
    source_id: int = 1
    rerank_score: float = 0.0
    snippet: str = ""
    query: str = ""
    saved_at: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    documents_count: int
    parent_chunks_count: int
    child_chunks_count: int
    qdrant_ready: bool
    embedding_model: str
    enable_reranker: bool
    reranker_model: str
    llm_mode: str
    providers: Dict[str, Any]


class FlashcardsRequest(BaseModel):
    subject: Optional[str] = "all"
    doc_ids: List[str] = Field(default_factory=list)
    topic: Optional[str] = None
    count: int = Field(default=10, ge=1, le=25)
    mode: Optional[LLMMode] = None
    provider: Optional[ProviderPreference] = None


class FlashcardQuickNotes(BaseModel):
    bullets: List[str] = Field(default_factory=list)
    key_formula_or_definition: str = ""


class FlashcardItem(BaseModel):
    id: str
    front: str
    back: str
    quick_notes: FlashcardQuickNotes = Field(default_factory=FlashcardQuickNotes)
    doc_id: str
    file_name: str
    page_number: int
    difficulty: DifficultyLevel


class FlashcardReviewRequest(BaseModel):
    card_id: str = Field(..., min_length=1, max_length=120)
    rating: Literal["again", "good", "easy"]
    subject: Optional[str] = None
    topic: Optional[str] = None
    front: Optional[str] = None


class QuizGenerateRequest(BaseModel):
    subject: Optional[str] = "all"
    doc_ids: List[str] = Field(default_factory=list)
    topic: Optional[str] = None
    count: int = Field(default=7, ge=5, le=10)
    mode: Optional[LLMMode] = None
    provider: Optional[ProviderPreference] = None


class QuizAnswerSubmission(BaseModel):
    question_id: str = Field(..., min_length=1)
    selected_option: Optional[int] = None
    text_answer: Optional[str] = None


class QuizGradeRequest(BaseModel):
    quiz_id: str = Field(..., min_length=1)
    answers: List[QuizAnswerSubmission] = Field(default_factory=list)
    mode: Optional[LLMMode] = None
    provider: Optional[ProviderPreference] = None


class TopicLinkItem(BaseModel):
    from_topic: str
    from_file: str
    from_page: int
    from_doc_id: str
    relation: str
    to_topic: str
    to_file: str
    to_page: int
    to_doc_id: str
    explanation: str


class FlashcardsResponse(BaseModel):
    cards: List[FlashcardItem]
    topic_links: List[TopicLinkItem]


def create_app(
    settings: Optional[Settings] = None,
    embedder: Optional[EmbeddingProvider] = None,
    parser: Optional[PDFParser] = None,
    reranker_scorer: Optional[RerankerScorer] = None,
    llm_router: Optional[LLMRouter] = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg.ensure_directories()
        sqlite_store = SQLiteStore(
            cfg.resolved_sqlite_path, database_url=cfg.database_url
        )
        jwt_seed = "|".join(
            part
            for part in (
                cfg.qdrant_url,
                cfg.qdrant_api_key,
                cfg.gemini_api_key,
                cfg.groq_api_key,
            )
            if part
        )
        jwt_secret = resolve_jwt_secret(
            cfg.jwt_secret, cfg.resolved_data_dir, fallback_seed=jwt_seed
        )
        pdf_parser = parser or PDFParser(
            max_pages=cfg.max_pdf_pages,
            fast_extract_threshold=cfg.fast_pdf_extract_threshold,
            gemini_api_key=cfg.gemini_api_key,
        )
        chunker = PagePinnedChunker(
            parent_chunk_tokens=cfg.parent_chunk_tokens,
            child_chunk_tokens=cfg.child_chunk_tokens,
            child_chunk_overlap=cfg.child_chunk_overlap,
        )
        embedding_provider = embedder or create_embedding_provider(
            embedding_model=cfg.embedding_model,
            ollama_host=cfg.ollama_host,
            embedding_provider=cfg.embedding_provider,
            gemini_api_key=cfg.gemini_api_key,
            max_retries=cfg.gemini_embed_max_retries,
            batch_delay_seconds=cfg.gemini_embed_batch_delay_s,
        )
        indexer = HybridIndexer(
            qdrant_path=(
                cfg.resolved_qdrant_path
                if cfg.qdrant_mode.strip().lower() != "cloud"
                else None
            ),
            sqlite_store=sqlite_store,
            embedder=embedding_provider,
            collection_name=cfg.qdrant_collection,
            rrf_k=cfg.rrf_k,
            min_dense_score=cfg.min_dense_score,
            qdrant_mode=cfg.qdrant_mode,
            qdrant_url=cfg.qdrant_url,
            qdrant_api_key=cfg.qdrant_api_key,
        )
        reranker = CrossEncoderReranker(
            sqlite_store=sqlite_store,
            enable_reranker=cfg.enable_reranker,
            model_name=cfg.reranker_model,
            scorer=reranker_scorer,
        )
        def _split_models(raw: str) -> tuple[str, ...]:
            return tuple(m.strip() for m in raw.split(",") if m.strip())

        tier_models = {
            "fast": {
                "groq": _split_models(cfg.fast_groq_models),
                "gemini": _split_models(cfg.fast_gemini_models),
                "ollama": _split_models(cfg.ollama_model),
            },
            "smart": {
                "groq": _split_models(cfg.smart_groq_models),
                "gemini": _split_models(cfg.smart_gemini_models),
                "ollama": _split_models(cfg.ollama_model),
            },
        }
        router = llm_router or LLMRouter(
            default_mode=cfg.llm_mode,  # type: ignore[arg-type]
            groq_api_key=cfg.groq_api_key,
            gemini_api_key=cfg.gemini_api_key,
            ollama_host=cfg.ollama_host,
            tier_models=tier_models,
        )
        agent_graph = AgenticRAGGraph(
            sqlite_store=sqlite_store,
            indexer=indexer,
            reranker=reranker,
            llm_router=router,
            candidate_k=cfg.reranker_candidate_k,
            rerank_top_k=cfg.reranker_top_k,
            max_retries=cfg.max_crag_retries,
            fast_full_doc_max_pages=cfg.fast_full_doc_max_pages,
            fast_full_doc_max_chars=cfg.fast_full_doc_max_chars,
            retrieval_timeout_s=cfg.retrieval_timeout_s,
            enable_llm_rerank=cfg.enable_llm_rerank,
        )

        app.state.settings = cfg
        app.state.jwt_secret = jwt_secret
        app.state.store = sqlite_store
        app.state.supabase_storage = SupabaseStorageClient(
            supabase_url=cfg.supabase_url,
            service_role_key=cfg.supabase_service_role_key,
            bucket=cfg.supabase_storage_bucket,
        )
        app.state.qdrant_user_store = (
            QdrantUserStore(indexer.client)
            if cfg.qdrant_mode.strip().lower() == "cloud"
            else None
        )
        app.state.parser = pdf_parser
        app.state.chunker = chunker
        app.state.indexer = indexer
        app.state.reranker = reranker
        app.state.llm_router = router
        app.state.agent_graph = agent_graph
        app.state.upload_jobs: Dict[str, Dict[str, Any]] = {}
        app.state.upload_subscribers: Dict[str, List[asyncio.Queue[Optional[Dict[str, Any]]]]] = {}
        app.state.upload_semaphore = asyncio.Semaphore(6)
        app.state.upload_tasks: set[asyncio.Task[Any]] = set()

        warmup_task: Optional[asyncio.Task[Any]] = None
        should_warmup_embedder = (
            embedder is None and not isinstance(embedding_provider, GeminiAPIEmbedder)
        )
        should_warmup_reranker = reranker_scorer is None and cfg.enable_reranker
        if cfg.enable_startup_warmup and (
            should_warmup_embedder or should_warmup_reranker
        ):
            def _warmup_models() -> None:
                if should_warmup_embedder:
                    try:
                        embedding_provider.embed_query("warmup")
                    except Exception as exc:
                        logging.getLogger(__name__).warning("Embedder warmup skipped: %s", exc)
                if should_warmup_reranker:
                    try:
                        reranker.warmup()
                    except Exception as exc:
                        logging.getLogger(__name__).warning("Reranker warmup skipped: %s", exc)

            warmup_task = asyncio.create_task(asyncio.to_thread(_warmup_models))

        try:
            yield
        finally:
            for bg_task in list(app.state.upload_tasks):
                if not bg_task.done():
                    bg_task.cancel()
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                try:
                    await warmup_task
                except BaseException:
                    pass
            indexer.close()

    def _rate_limit_key(request: Request) -> str:
        # Render sits behind Cloudflare, so the socket peer is the proxy for every user.
        # Cloudflare always overwrites CF-Connecting-IP with the real client address, so it is
        # safe to trust there. X-Forwarded-For is client-controlled (its first entry can be
        # forged to dodge limits) and is deliberately never used.
        if os.getenv("RENDER") or os.getenv("TRUST_PROXY_HEADERS") == "1":
            cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
            if cf_ip:
                return cf_ip
        return get_remote_address(request)

    limiter = Limiter(
        key_func=_rate_limit_key,
        default_limits=[cfg.rate_limit_default],
    )

    docs_on = bool(cfg.enable_api_docs)
    app = FastAPI(
        title="Agentic RAG Study Backend",
        version="0.3.0",
        description="Upgrade Sprint 2: Multi-User Auth, Isolated Per-User RAG, Dashboard & Mobile PWA",
        lifespan=lifespan,
        docs_url="/docs" if docs_on else None,
        redoc_url="/redoc" if docs_on else None,
        openapi_url="/openapi.json" if docs_on else None,
    )
    app.state.limiter = limiter
    app.state.rate_limit_key = _rate_limit_key

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please slow down and try again shortly."},
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception):
        safe = sanitize_error_message(
            exc,
            secrets=(cfg.gemini_api_key, cfg.groq_api_key, cfg.qdrant_api_key),
        )
        # Keep details in the server log; clients only get a reference id.
        ref = uuid.uuid4().hex[:10]
        logger.error("Unhandled error [%s] %s %s: %s", ref, request.method, request.url.path, safe)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error. Reference: {ref}"},
        )

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        path = request.url.path
        if path.startswith("/auth/") or path in ("/quota", "/dashboard"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.parsed_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    FREE_DAILY_QUOTA = int(os.getenv("FREE_DAILY_QUOTA", "20") or "20")

    @app.middleware("http")
    async def byok_headers_middleware(request: Request, call_next):
        user_groq = request.headers.get("X-User-Groq-Key")
        user_gemini = request.headers.get("X-User-Gemini-Key")
        token = set_request_byok_keys(user_groq, user_gemini)
        try:
            return await call_next(request)
        finally:
            reset_request_byok_keys(token)

    def _enforce_daily_quota(user_id: str) -> None:
        if has_request_byok_keys() or FREE_DAILY_QUOTA <= 0:
            return
        store_obj: SQLiteStore = app.state.store
        used = store_obj.get_daily_quota_usage(user_id)
        if used >= FREE_DAILY_QUOTA:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Daily free limit reached ({used}/{FREE_DAILY_QUOTA} requests today). "
                    "Add your own free Groq or Gemini API key in Settings → API Keys (BYOK) for unlimited access."
                ),
            )


    def _secrets_tuple() -> tuple[Optional[str], ...]:
        cfg_state: Settings = app.state.settings
        return (cfg_state.gemini_api_key, cfg_state.groq_api_key, cfg_state.qdrant_api_key)

    def _publish_job_update(job_id: str, patch: Dict[str, Any]) -> None:
        job = app.state.upload_jobs.get(job_id)
        if not job:
            return
        job.update(patch)
        snapshot = dict(job)
        queues = app.state.upload_subscribers.get(job_id) or []
        for q in queues:
            q.put_nowait(snapshot)
            if snapshot.get("status") in ("completed", "failed"):
                q.put_nowait(None)

    def _set_auth_cookie(
        response: Response,
        token: str,
        remember_me: bool,
        request: Optional[Request] = None,
    ) -> None:
        is_https = False
        if request is not None:
            proto = request.headers.get("x-forwarded-proto", request.url.scheme)
            is_https = proto.split(",")[0].strip().lower() == "https"
        max_age = (
            cfg.jwt_remember_days * 86400
            if remember_me
            else cfg.jwt_expire_hours * 3600
        )
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            secure=is_https,
            samesite="lax",
            max_age=max_age,
            path="/",
        )

    @app.post("/auth/signup", response_model=AuthSessionResponse)
    @limiter.limit(cfg.rate_limit_auth)
    async def signup(
        request: Request,
        response: Response,
        payload: AuthRequest,
    ) -> AuthSessionResponse:
        store: SQLiteStore = app.state.store
        qdrant_user_store: Optional[QdrantUserStore] = app.state.qdrant_user_store
        try:
            clean_email = normalize_email(payload.email)
            pw_hash = hash_password(payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        existing = store.get_user_by_email(clean_email)
        if existing is None and qdrant_user_store is not None:
            remote = qdrant_user_store.get_user_by_email(clean_email)
            if remote is not None:
                existing = store.upsert_user(
                    user_id=remote["user_id"],
                    email=remote["email"],
                    display_name=remote["display_name"],
                    password_hash=remote["password_hash"],
                    created_at=remote["created_at"],
                )

        if existing is not None:
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists. Please sign in.",
            )

        user_id = str(uuid.uuid4())
        display_name = extract_display_name(clean_email)
        created = store.create_user(
            user_id=user_id,
            email=clean_email,
            display_name=display_name,
            password_hash=pw_hash,
        )
        if qdrant_user_store is not None:
            try:
                qdrant_user_store.upsert_user(
                    user_id=created.user_id,
                    email=created.email,
                    display_name=created.display_name,
                    password_hash=created.password_hash,
                    created_at=created.created_at,
                )
            except Exception as exc:
                logger.warning("Failed syncing new user to Qdrant Cloud (%s)", exc)

        auth_user = AuthUser(
            user_id=created.user_id,
            email=created.email,
            display_name=created.display_name,
            created_at=created.created_at,
        )
        ttl = timedelta(
            days=cfg.jwt_remember_days if payload.remember_me else 0,
            hours=0 if payload.remember_me else cfg.jwt_expire_hours,
        )
        token = create_access_token(auth_user, app.state.jwt_secret, ttl)
        _set_auth_cookie(response, token, payload.remember_me, request)
        return AuthSessionResponse(
            access_token=token,
            user=AuthUserResponse(
                user_id=auth_user.user_id,
                email=auth_user.email,
                display_name=auth_user.display_name,
                created_at=auth_user.created_at,
            ),
        )

    @app.post("/auth/login", response_model=AuthSessionResponse)
    @limiter.limit(cfg.rate_limit_auth)
    async def login(
        request: Request,
        response: Response,
        payload: AuthRequest,
    ) -> AuthSessionResponse:
        store: SQLiteStore = app.state.store
        qdrant_user_store: Optional[QdrantUserStore] = app.state.qdrant_user_store
        try:
            clean_email = normalize_email(payload.email)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        user_row = store.get_user_by_email(clean_email)
        if user_row is None and qdrant_user_store is not None:
            remote = qdrant_user_store.get_user_by_email(clean_email)
            if remote is not None:
                user_row = store.upsert_user(
                    user_id=remote["user_id"],
                    email=remote["email"],
                    display_name=remote["display_name"],
                    password_hash=remote["password_hash"],
                    created_at=remote["created_at"],
                )

        # Same response for "unknown email" and "wrong password" so the endpoint can't
        # be used to discover which emails have accounts. A dummy hash check keeps the
        # response time comparable for both cases.
        invalid_login = HTTPException(
            status_code=401,
            detail="Incorrect email or password.",
        )
        if user_row is None:
            verify_password(payload.password, _DUMMY_PASSWORD_HASH)
            raise invalid_login
        if not verify_password(payload.password, user_row.password_hash):
            raise invalid_login

        auth_user = AuthUser(
            user_id=user_row.user_id,
            email=user_row.email,
            display_name=user_row.display_name,
            created_at=user_row.created_at,
        )
        ttl = timedelta(
            days=cfg.jwt_remember_days if payload.remember_me else 0,
            hours=0 if payload.remember_me else cfg.jwt_expire_hours,
        )
        token = create_access_token(auth_user, app.state.jwt_secret, ttl)
        _set_auth_cookie(response, token, payload.remember_me, request)
        return AuthSessionResponse(
            access_token=token,
            user=AuthUserResponse(
                user_id=auth_user.user_id,
                email=auth_user.email,
                display_name=auth_user.display_name,
                created_at=auth_user.created_at,
            ),
        )

    @app.post("/auth/logout")
    async def logout(response: Response) -> Dict[str, str]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"status": "logged_out"}

    @app.post("/auth/forgot-password")
    @limiter.limit(cfg.rate_limit_auth)
    async def forgot_password(
        request: Request,
        payload: ForgotPasswordRequest,
        background_tasks: BackgroundTasks,
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        qdrant_user_store: Optional[QdrantUserStore] = app.state.qdrant_user_store
        try:
            clean_email = normalize_email(payload.email)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        user_row = store.get_user_by_email(clean_email)
        if user_row is None and qdrant_user_store is not None:
            remote = qdrant_user_store.get_user_by_email(clean_email)
            if remote is not None:
                user_row = store.upsert_user(
                    user_id=remote["user_id"],
                    email=remote["email"],
                    display_name=remote["display_name"],
                    password_hash=remote["password_hash"],
                    created_at=remote["created_at"],
                )

        generic_reply = {
            "status": "ok",
            "message": "If an account exists for that email, a 6-digit code has been sent.",
        }
        if user_row is None:
            return generic_reply

        otp_code = generate_reset_otp()
        code_hash = hash_reset_code(clean_email, otp_code)
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
        store.save_password_reset(
            email=clean_email,
            code_hash=code_hash,
            expires_at=expires_at,
        )

        if (cfg.resend_api_key or "").strip() or (cfg.brevo_api_key or "").strip():
            # Send in the background so an existing account is not slower to answer than an
            # unknown one (response time would otherwise reveal which emails are registered).
            async def _deliver_reset_email() -> None:
                try:
                    await send_password_reset_email(
                        to_email=clean_email,
                        code=otp_code,
                        resend_api_key=cfg.resend_api_key,
                        brevo_api_key=cfg.brevo_api_key,
                        mail_from_email=cfg.mail_from_email,
                    )
                except Exception as bg_exc:
                    logger.error(
                        "Password reset email failed: %s",
                        sanitize_error_message(
                            bg_exc, secrets=(cfg.resend_api_key, cfg.brevo_api_key)
                        ),
                    )

            background_tasks.add_task(_deliver_reset_email)
            return generic_reply

        try:
            delivery_info = await send_password_reset_email(
                to_email=clean_email,
                code=otp_code,
                resend_api_key=cfg.resend_api_key,
                brevo_api_key=cfg.brevo_api_key,
                mail_from_email=cfg.mail_from_email,
            )
        except Exception as exc:
            safe_err = sanitize_error_message(
                exc, secrets=(cfg.resend_api_key, cfg.brevo_api_key)
            )
            raise HTTPException(
                status_code=502,
                detail=f"Could not send verification email: {safe_err}",
            ) from exc

        reply = dict(generic_reply)
        if delivery_info.get("dev_notice"):
            reply["delivery"] = delivery_info["delivery"]
            reply["dev_notice"] = delivery_info["dev_notice"]
        return reply

    @app.post("/auth/reset-password")
    @limiter.limit(cfg.rate_limit_auth)
    async def reset_password(
        request: Request,
        payload: ResetPasswordRequest,
    ) -> Dict[str, str]:
        store: SQLiteStore = app.state.store
        qdrant_user_store: Optional[QdrantUserStore] = app.state.qdrant_user_store
        try:
            clean_email = normalize_email(payload.email)
            new_pw_hash = hash_password(payload.new_password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        clean_code = (payload.code or "").strip()
        if not re.fullmatch(r"\d{6}", clean_code):
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid 6-digit verification code.",
            )

        user_row = store.get_user_by_email(clean_email)
        if user_row is None and qdrant_user_store is not None:
            remote = qdrant_user_store.get_user_by_email(clean_email)
            if remote is not None:
                user_row = store.upsert_user(
                    user_id=remote["user_id"],
                    email=remote["email"],
                    display_name=remote["display_name"],
                    password_hash=remote["password_hash"],
                    created_at=remote["created_at"],
                )
        if user_row is None:
            raise HTTPException(
                status_code=404,
                detail="No account found for this email — please click Create Account",
            )

        reset_row = store.get_password_reset(clean_email)
        if reset_row is None:
            raise HTTPException(
                status_code=400,
                detail="No active reset code found. Please request a new 6-digit code.",
            )

        try:
            exp_dt = datetime.fromisoformat(reset_row["expires_at"])
        except Exception:
            exp_dt = datetime.now(timezone.utc) - timedelta(seconds=1)
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > exp_dt:
            store.delete_password_reset(clean_email)
            raise HTTPException(
                status_code=400,
                detail="Verification code has expired. Please request a new code.",
            )

        if int(reset_row["attempts"]) >= 5:
            raise HTTPException(
                status_code=429,
                detail="Maximum verification attempts (5) exceeded. Please request a new code.",
            )

        if not verify_reset_code(clean_email, clean_code, reset_row["code_hash"]):
            attempts = store.increment_password_reset_attempts(clean_email)
            remaining = max(0, 5 - attempts)
            if remaining == 0:
                raise HTTPException(
                    status_code=429,
                    detail="Maximum verification attempts (5) exceeded. Please request a new code.",
                )
            raise HTTPException(
                status_code=400,
                detail=f"Invalid verification code ({remaining} attempt{'' if remaining == 1 else 's'} remaining).",
            )

        updated = store.update_user_password(clean_email, new_pw_hash)
        store.delete_password_reset(clean_email)
        if updated is not None and qdrant_user_store is not None:
            try:
                qdrant_user_store.upsert_user(
                    user_id=updated.user_id,
                    email=updated.email,
                    display_name=updated.display_name,
                    password_hash=updated.password_hash,
                    created_at=updated.created_at,
                )
            except Exception as exc:
                logger.warning("Failed syncing reset password to Qdrant Cloud (%s)", exc)

        return {
            "status": "ok",
            "message": "Password reset successful. Sign in with your new password.",
        }

    @app.get("/auth/me", response_model=AuthUserResponse)
    async def auth_me(user: AuthUser = Depends(get_current_user)) -> AuthUserResponse:
        return AuthUserResponse(
            user_id=user.user_id,
            email=user.email,
            display_name=user.display_name,
            created_at=user.created_at,
        )

    def _ingest_stage1_sqlite(
        *,
        doc_id: str,
        user_id: str,
        file_path: Path,
        original_name: str,
        clean_subject: str,
        on_stage: Optional[Any] = None,
    ) -> tuple[Any, UploadResponse]:
        """Stage 1 (<1s): Parse text page-by-page and persist to SQLite with ready_for_chat=True."""
        store: SQLiteStore = app.state.store
        pdf_parser: PDFParser = app.state.parser
        chunker: PagePinnedChunker = app.state.chunker

        if on_stage:
            on_stage("parsing", "Extracting pages & text…", 20, False, False)
        parsed = pdf_parser.parse(pdf_path=file_path, subject=clean_subject, file_name=original_name, fast_mode=True)
        if on_stage:
            on_stage("chunking", f"Saving {parsed.page_count} page(s) to SQLite…", 40, False, False)
        chunked = chunker.chunk_pages(
            doc_id=doc_id, pages=parsed.pages, user_id=user_id
        )

        store.save_document(
            doc_id=doc_id,
            file_name=original_name,
            subject=clean_subject,
            file_path=str(file_path),
            page_count=parsed.page_count,
            scanned_pages=parsed.scanned_pages,
            ocr_pages=parsed.ocr_pages,
            warnings=parsed.warnings,
            user_id=user_id,
            ready_for_chat=True,
            indexed_vectors=False,
            status="ready_bm25",
        )
        store.save_parent_chunks(chunked.parents, user_id=user_id)
        store.save_child_chunks(chunked.children, user_id=user_id)
        store.log_study_activity(
            user_id=user_id,
            activity_type="upload",
            subject=clean_subject,
            topic=original_name,
        )

        stage1_resp = UploadResponse(
            doc_id=doc_id,
            file_name=original_name,
            subject=clean_subject,
            page_count=parsed.page_count,
            parent_chunks_count=len(chunked.parents),
            child_chunks_count=len(chunked.children),
            scanned_pages=parsed.scanned_pages,
            ocr_pages=parsed.ocr_pages,
            warnings=parsed.warnings,
            ready_for_chat=True,
            indexed_vectors=False,
            status="ready_bm25",
        )
        return chunked.children, stage1_resp

    def _ingest_stage2_vectors(
        *,
        doc_id: str,
        user_id: str,
        children: Any,
    ) -> None:
        """Stage 2 (background): Embed child chunks and upsert vectors into Qdrant."""
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer
        indexer.index_children(children, user_id=user_id)
        store.mark_document_indexed(
            doc_id,
            user_id=user_id,
            ready_for_chat=True,
            indexed_vectors=True,
            status="indexed",
        )

    def _ingest_sync(
        *,
        doc_id: str,
        user_id: str,
        file_path: Path,
        original_name: str,
        clean_subject: str,
        on_stage: Optional[Any] = None,
    ) -> UploadResponse:
        children, stage1_resp = _ingest_stage1_sqlite(
            doc_id=doc_id,
            user_id=user_id,
            file_path=file_path,
            original_name=original_name,
            clean_subject=clean_subject,
            on_stage=on_stage,
        )
        if on_stage:
            on_stage("indexing", f"Indexing {len(children)} chunks…", 75, True, False)
        _ingest_stage2_vectors(doc_id=doc_id, user_id=user_id, children=children)
        return UploadResponse(
            **{
                **stage1_resp.model_dump(),
                "indexed_vectors": True,
                "status": "indexed",
            }
        )

    async def _run_background_upload(
        *,
        job_id: str,
        doc_id: str,
        user_id: str,
        file_path: Path,
        original_name: str,
        clean_subject: str,
    ) -> None:
        loop = asyncio.get_running_loop()
        store: SQLiteStore = app.state.store

        def _on_stage(
            status: str,
            stage: str,
            progress: int,
            ready_for_chat: bool = False,
            indexed_vectors: bool = False,
        ) -> None:
            loop.call_soon_threadsafe(
                _publish_job_update,
                job_id,
                {
                    "status": status,
                    "stage": stage,
                    "progress": progress,
                    "ready_for_chat": ready_for_chat,
                    "indexed_vectors": indexed_vectors,
                },
            )

        stage1_done = False
        stage1_resp: Optional[UploadResponse] = None
        children: Any = ()

        try:
            async with app.state.upload_semaphore:
                children, stage1_resp = await asyncio.to_thread(
                    _ingest_stage1_sqlite,
                    doc_id=doc_id,
                    user_id=user_id,
                    file_path=file_path,
                    original_name=original_name,
                    clean_subject=clean_subject,
                    on_stage=_on_stage,
                )
            stage1_done = True

            # Mark immediately ready_bm25 so user can chat in <0.5s while Qdrant embeds run in background
            _publish_job_update(
                job_id,
                {
                    "status": "ready_bm25",
                    "stage": "Ready for chat! Indexing vectors in background…",
                    "progress": 60,
                    "ready_for_chat": True,
                    "indexed_vectors": False,
                    "result": stage1_resp.model_dump(),
                    "error": None,
                },
            )
        except (PDFPageLimitError, UnsupportedFileTypeError, FileSizeLimitError) as exc:
            store.delete_document(doc_id, user_id=user_id)
            if file_path.exists():
                file_path.unlink(missing_ok=True)
            _publish_job_update(
                job_id,
                {
                    "status": "failed",
                    "stage": "Validation error",
                    "progress": 100,
                    "ready_for_chat": False,
                    "indexed_vectors": False,
                    "error": sanitize_error_message(exc, secrets=_secrets_tuple()),
                },
            )
            return
        except Exception as exc:
            store.delete_document(doc_id, user_id=user_id)
            if file_path.exists():
                file_path.unlink(missing_ok=True)
            _publish_job_update(
                job_id,
                {
                    "status": "failed",
                    "stage": "Failed",
                    "progress": 100,
                    "ready_for_chat": False,
                    "indexed_vectors": False,
                    "error": sanitize_error_message(
                        f"Ingestion failed: {exc}", secrets=_secrets_tuple()
                    ),
                },
            )
            return

        if not stage1_done or stage1_resp is None:
            return

        # Stage 2 runs non-blocking with strict try/except/finally so UI "Indexing..." never hangs
        stage2_ok = False
        stage2_err: Optional[str] = None
        # Persist raw PDF to Supabase Storage concurrently in background (doesn't slow down Stage 1!)
        sb_storage: SupabaseStorageClient = app.state.supabase_storage
        if sb_storage.enabled and file_path.exists():
            async def _persist_to_supabase_storage() -> None:
                try:
                    raw_bytes = await asyncio.to_thread(file_path.read_bytes)
                    ext_mime = MIME_BY_EXTENSION.get(file_path.suffix.lower(), "application/octet-stream")
                    storage_obj = await asyncio.to_thread(
                        sb_storage.upload_bytes,
                        user_id=user_id,
                        doc_id=doc_id,
                        file_name=original_name,
                        data=raw_bytes,
                        content_type=ext_mime,
                    )
                    if storage_obj:
                        store.update_document_storage_path(doc_id, storage_obj, user_id=user_id)
                except Exception as sb_exc:
                    logger.warning("Background Supabase Storage upload failed for %s: %s", doc_id, sb_exc)
            asyncio.create_task(_persist_to_supabase_storage())

        try:
            await asyncio.to_thread(
                _ingest_stage2_vectors,
                doc_id=doc_id,
                user_id=user_id,
                children=children,
            )
            stage2_ok = True
        except Exception as exc:
            stage2_err = sanitize_error_message(
                f"Vector indexing deferred: {exc}", secrets=_secrets_tuple()
            )
            logger.warning("Stage 2 vector indexing degraded for %s: %s", doc_id, stage2_err)
        finally:
            final_resp = stage1_resp.model_dump()
            final_resp["indexed_vectors"] = stage2_ok
            final_resp["status"] = "indexed" if stage2_ok else "ready_bm25"
            _publish_job_update(
                job_id,
                {
                    "status": "completed",
                    "stage": "Indexed cleanly"
                    if stage2_ok
                    else "Ready for chat (BM25/Full-Doc active)",
                    "progress": 100,
                    "ready_for_chat": True,
                    "indexed_vectors": stage2_ok,
                    "result": final_resp,
                    "error": stage2_err,
                },
            )

    @app.post("/upload")
    async def upload_pdf(
        request: Request,
        file: UploadFile = File(...),
        subject: str = Form(...),
        background: bool = Form(default=False),
        two_stage: bool = Form(default=False),
        async_query: Optional[bool] = Query(default=None, alias="async"),
        user: AuthUser = Depends(get_current_user),
    ):
        clean_subject = subject.strip()
        if not clean_subject:
            raise HTTPException(status_code=400, detail="Subject must not be empty.")

        clean_subject = app.state.store.canonical_subject_name(user.user_id, clean_subject)
        original_name = Path(file.filename or "document.pdf").name
        ext = Path(original_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{ext or 'unknown'}'. "
                    "Supported formats: PDF, PPTX, DOCX, TXT, MD, PNG, JPG, JPEG, WEBP."
                ),
            )

        max_bytes = max(1, int(app.state.settings.max_upload_mb)) * 1024 * 1024
        too_large = HTTPException(
            status_code=413,
            detail=f"File exceeds maximum upload size of {app.state.settings.max_upload_mb} MB.",
        )
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes + 1024 * 1024:
            raise too_large  # reject before reading the body

        # Stream to disk in 1 MB chunks instead of holding the whole file in RAM
        # (a 100 MB upload previously needed 100 MB+ of memory on a small instance).
        doc_id = str(uuid.uuid4())
        stored_path = app.state.settings.resolved_pdf_storage_dir / f"{doc_id}{ext}"
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        head = b""
        hasher = hashlib.sha256()
        try:
            with stored_path.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    if not head:
                        head = chunk[:1024]
                    total_bytes += len(chunk)
                    hasher.update(chunk)
                    if total_bytes > max_bytes:
                        raise too_large
                    await asyncio.to_thread(out.write, chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if ext == ".pdf" and not head.lstrip().startswith(b"%PDF-"):
                raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")
        except BaseException:
            stored_path.unlink(missing_ok=True)
            raise

        # Duplicate detection: the same file re-uploaded into the same subject reuses the
        # existing document instead of re-embedding it and creating duplicate citations.
        content_hash = hasher.hexdigest()
        dup_store: SQLiteStore = app.state.store
        duplicate = dup_store.find_duplicate_document(
            user_id=user.user_id, subject=clean_subject, content_hash=content_hash
        )
        if duplicate is not None:
            stored_path.unlink(missing_ok=True)  # already stored; drop the redundant copy
            dup_parents = dup_store.list_parent_chunks(doc_id=duplicate.doc_id, user_id=user.user_id)
            dup_children = dup_store.list_child_chunks(doc_id=duplicate.doc_id, user_id=user.user_id)
            dup_result = {
                "doc_id": duplicate.doc_id,
                "file_name": duplicate.file_name,
                "subject": duplicate.subject,
                "page_count": duplicate.page_count,
                "parent_chunks_count": len(dup_parents),
                "child_chunks_count": len(dup_children),
                "scanned_pages": list(duplicate.scanned_pages),
                "ocr_pages": list(duplicate.ocr_pages),
                "warnings": list(duplicate.warnings)
                + ["This file was already uploaded to this subject; reusing the existing copy."],
                "ready_for_chat": True,
                "indexed_vectors": bool(duplicate.indexed_vectors),
                "status": "duplicate",
            }
            if background or bool(async_query):
                dup_job_id = str(uuid.uuid4())
                dup_job = {
                    "job_id": dup_job_id,
                    "doc_id": duplicate.doc_id,
                    "user_id": user.user_id,
                    "file_name": duplicate.file_name,
                    "subject": duplicate.subject,
                    "status": "completed",
                    "stage": "Already uploaded — reusing existing document.",
                    "progress": 100,
                    "ready_for_chat": True,
                    "indexed_vectors": bool(duplicate.indexed_vectors),
                    "result": dup_result,
                    "error": None,
                }
                app.state.upload_jobs[dup_job_id] = dup_job
                return JSONResponse(
                    status_code=202,
                    content={k: v for k, v in dup_job.items() if k != "user_id"},
                )
            return dup_result

        inflight_doc_id = dup_store.find_inflight_upload(
            user_id=user.user_id, subject=clean_subject, content_hash=content_hash
        )
        if inflight_doc_id:
            stored_path.unlink(missing_ok=True)  # identical upload already in progress
            running = next(
                (
                    j
                    for j in app.state.upload_jobs.values()
                    if j.get("doc_id") == inflight_doc_id and j.get("user_id") == user.user_id
                ),
                None,
            )
            if running is not None and (background or bool(async_query)):
                return JSONResponse(
                    status_code=202,
                    content={k: v for k, v in running.items() if k != "user_id"},
                )
            raise HTTPException(
                status_code=409,
                detail="This file is already being uploaded and processed. Please wait a moment.",
            )
        dup_store.register_upload_hash(
            user_id=user.user_id, subject=clean_subject, content_hash=content_hash, doc_id=doc_id
        )

        use_background = background or bool(async_query)
        if use_background:
            job_id = str(uuid.uuid4())
            job_payload: Dict[str, Any] = {
                "job_id": job_id,
                "doc_id": doc_id,
                "user_id": user.user_id,
                "file_name": original_name,
                "subject": clean_subject,
                "status": "queued",
                "stage": "Queued for processing…",
                "progress": 5,
                "ready_for_chat": False,
                "indexed_vectors": False,
                "result": None,
                "error": None,
            }
            app.state.upload_jobs[job_id] = job_payload
            task = asyncio.create_task(
                _run_background_upload(
                    job_id=job_id,
                    doc_id=doc_id,
                    user_id=user.user_id,
                    file_path=stored_path,
                    original_name=original_name,
                    clean_subject=clean_subject,
                )
            )
            app.state.upload_tasks.add(task)
            task.add_done_callback(app.state.upload_tasks.discard)
            return JSONResponse(
                status_code=202,
                content={k: v for k, v in job_payload.items() if k != "user_id"},
            )

        store: SQLiteStore = app.state.store
        try:
            if two_stage:
                children, stage1_resp = await asyncio.to_thread(
                    _ingest_stage1_sqlite,
                    doc_id=doc_id,
                    user_id=user.user_id,
                    file_path=stored_path,
                    original_name=original_name,
                    clean_subject=clean_subject,
                )

                async def _detached_stage2() -> None:
                    try:
                        await asyncio.to_thread(
                            _ingest_stage2_vectors,
                            doc_id=doc_id,
                            user_id=user.user_id,
                            children=children,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Background Stage 2 vector indexing degraded for %s: %s",
                            doc_id,
                            sanitize_error_message(exc, secrets=_secrets_tuple()),
                        )

                vtask = asyncio.create_task(_detached_stage2())
                app.state.upload_tasks.add(vtask)
                vtask.add_done_callback(app.state.upload_tasks.discard)
                return stage1_resp

            result = await asyncio.to_thread(
                _ingest_sync,
                doc_id=doc_id,
                user_id=user.user_id,
                file_path=stored_path,
                original_name=original_name,
                clean_subject=clean_subject,
            )
            return result
        except (PDFPageLimitError, UnsupportedFileTypeError, FileSizeLimitError) as exc:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_message(exc, secrets=_secrets_tuple()),
            ) from exc
        except Exception as exc:
            store.delete_document(doc_id, user_id=user.user_id)
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=sanitize_error_message(
                    f"Ingestion failed: {exc}", secrets=_secrets_tuple()
                ),
            ) from exc

    @app.get("/upload/status/{job_id}", response_model=UploadJobResponse)
    async def get_upload_status(
        job_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> UploadJobResponse:
        job = app.state.upload_jobs.get(job_id)
        if not job or job.get("user_id") != user.user_id:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        return UploadJobResponse(**{k: v for k, v in job.items() if k != "user_id"})

    @app.get("/upload/jobs", response_model=List[UploadJobResponse])
    async def list_upload_jobs(
        user: AuthUser = Depends(get_current_user),
    ) -> List[UploadJobResponse]:
        return [
            UploadJobResponse(**{k: v for k, v in job.items() if k != "user_id"})
            for job in app.state.upload_jobs.values()
            if job.get("user_id") == user.user_id
        ]

    @app.get("/upload/events/{job_id}")
    async def stream_upload_events(
        job_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> StreamingResponse:
        job = app.state.upload_jobs.get(job_id)
        if not job or job.get("user_id") != user.user_id:
            raise HTTPException(status_code=404, detail="Upload job not found.")

        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        app.state.upload_subscribers.setdefault(job_id, []).append(queue)
        snapshot = {k: v for k, v in job.items() if k != "user_id"}

        async def event_gen():
            try:
                event_name = (
                    "completed"
                    if snapshot["status"] == "completed"
                    else "error"
                    if snapshot["status"] == "failed"
                    else "progress"
                )
                yield f"event: {event_name}\ndata: {json.dumps(snapshot)}\n\n"
                if snapshot["status"] in ("completed", "failed"):
                    return
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ev = (
                        "completed"
                        if item["status"] == "completed"
                        else "error"
                        if item["status"] == "failed"
                        else "progress"
                    )
                    yield f"event: {ev}\ndata: {json.dumps(item)}\n\n"
                    if item["status"] in ("completed", "failed"):
                        break
            finally:
                subs = app.state.upload_subscribers.get(job_id)
                if subs and queue in subs:
                    subs.remove(queue)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/subjects", response_model=List[SubjectCountItem])
    async def list_subjects(
        user: AuthUser = Depends(get_current_user),
    ) -> List[SubjectCountItem]:
        store: SQLiteStore = app.state.store
        return [
            SubjectCountItem(**row)
            for row in store.get_subject_counts(user_id=user.user_id)
        ]

    @app.post("/subjects", response_model=SubjectCountItem)
    async def create_subject(
        payload: SubjectCreateRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> SubjectCountItem:
        clean = payload.name.strip()
        if not clean:
            raise HTTPException(status_code=400, detail="Subject name is required.")
        store: SQLiteStore = app.state.store
        clean = store.canonical_subject_name(user.user_id, clean)
        store.upsert_subject(
            user_id=user.user_id,
            name=clean,
            pinned=payload.pinned,
        )
        rows = store.get_subject_counts(user_id=user.user_id)
        match = next((r for r in rows if r["subject"] == clean), None)
        return SubjectCountItem(
            **(
                match
                or {
                    "subject": clean,
                    "document_count": 0,
                    "total_pages": 0,
                    "chat_count": 0,
                    "pinned": payload.pinned,
                }
            )
        )

    @app.delete("/subjects/{subject_name}")
    async def delete_subject_folder(
        subject_name: str,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer
        docs = store.list_documents(subject=subject_name, user_id=user.user_id)
        for doc in docs:
            indexer.delete_document(doc.doc_id, user_id=user.user_id)
            store.delete_document(doc.doc_id, user_id=user.user_id)
            sb_storage: SupabaseStorageClient = app.state.supabase_storage
            if sb_storage.enabled and doc.storage_path:
                sb_storage.delete_object(doc.storage_path)
            p = Path(doc.file_path)
            if p.exists():
                p.unlink(missing_ok=True)
        store.delete_subject_folder(user.user_id, subject_name)
        return {"status": "deleted", "subject": subject_name, "deleted_documents": len(docs)}

    @app.get("/documents", response_model=List[DocumentItem])
    async def list_documents(
        subject: Optional[str] = Query(default=None),
        user: AuthUser = Depends(get_current_user),
    ) -> List[DocumentItem]:
        store: SQLiteStore = app.state.store
        docs = store.list_documents(subject=subject, user_id=user.user_id)
        return [
            DocumentItem(
                doc_id=d.doc_id,
                file_name=d.file_name,
                subject=d.subject,
                page_count=d.page_count,
                scanned_pages=d.scanned_pages,
                ocr_pages=d.ocr_pages,
                warnings=d.warnings,
                created_at=d.created_at,
                ready_for_chat=d.ready_for_chat,
                indexed_vectors=d.indexed_vectors,
                status=d.status,
            )
            for d in docs
        ]

    @app.get("/chunks/galaxy")
    async def get_galaxy_chunks(
        subject: Optional[str] = Query(default=None),
        doc_id: Optional[str] = Query(default=None),
        limit: int = Query(default=400, ge=10, le=1000),
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        chunks = store.list_galaxy_chunks(
            user_id=user.user_id,
            subject=subject,
            doc_id=doc_id,
            limit=limit,
        )
        return {
            "total_chunks": len(chunks),
            "chunks": chunks,
        }

    @app.post("/search-test", response_model=SearchTestResponse)
    async def search_test(
        payload: SearchTestRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> SearchTestResponse:
        indexer: HybridIndexer = app.state.indexer
        clean_subj = (payload.subject or "").strip()
        norm_subj = None if not clean_subj or clean_subj.lower() == "all" else clean_subj
        hits = indexer.search(
            query=payload.query,
            subject=norm_subj,
            doc_id=payload.doc_id or None,
            top_k=payload.top_k,
            user_id=user.user_id,
        )
        return SearchTestResponse(
            query=payload.query,
            total_results=len(hits),
            results=[
                SearchResultItem(
                    child_id=h.child_id,
                    parent_id=h.parent_id,
                    doc_id=h.doc_id,
                    subject=h.subject,
                    file_name=h.file_name,
                    page_number=h.page_number,
                    page_numbers=h.page_numbers,
                    heading=h.heading,
                    rrf_score=h.rrf_score,
                    dense_score=h.dense_score,
                    bm25_score=h.bm25_score,
                    dense_rank=h.dense_rank,
                    bm25_rank=h.bm25_rank,
                    child_text=h.child_text,
                    parent_text=h.parent_text,
                )
                for h in hits
            ],
        )

    @app.get("/pdf/{doc_id}")
    async def get_pdf(
        doc_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> FileResponse:
        store: SQLiteStore = app.state.store
        doc = store.get_document(doc_id, user_id=user.user_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        file_path = Path(doc.file_path)
        if not file_path.exists():
            sb_storage: SupabaseStorageClient = app.state.supabase_storage
            storage_key = doc.storage_path or sb_storage.build_object_path(
                user.user_id, doc.doc_id, doc.file_name
            )
            restored = sb_storage.download_bytes(storage_key) if sb_storage.enabled else None
            if restored:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_bytes(restored)
            else:
                raise HTTPException(
                    status_code=404,
                    detail="Stored document file not found on disk. Switch to Text View or configure Supabase Storage.",
                )

        ext = Path(doc.file_name).suffix.lower() or file_path.suffix.lower()
        media_type = MIME_BY_EXTENSION.get(ext, "application/octet-stream")

        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            filename=doc.file_name,
            content_disposition_type="inline",
            headers={
                # Only the app's own origins may frame a document (the UI loads it as a blob: URL).
                "Content-Security-Policy": "frame-ancestors 'self' "
                + " ".join(app.state.settings.parsed_allowed_origins),
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, no-store",
            },
        )

    @app.get("/documents/{doc_id}/pages", response_model=DocumentPagesResponse)
    async def get_document_pages(
        doc_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> DocumentPagesResponse:
        store: SQLiteStore = app.state.store
        doc = store.get_document(doc_id, user_id=user.user_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        parents = store.list_parent_chunks(doc_id=doc_id, user_id=user.user_id)
        by_page: Dict[int, Dict[str, Any]] = {}
        for p in parents:
            entry = by_page.setdefault(
                p.page_number,
                {"page_number": p.page_number, "heading": p.heading, "parts": []},
            )
            entry["parts"].append(p.content)

        pages = [
            DocumentPageItem(
                page_number=page_num,
                heading=data["heading"],
                content="\n\n".join(_strip_index_header(part) for part in data["parts"]),
            )
            for page_num, data in sorted(by_page.items())
        ]
        return DocumentPagesResponse(
            doc_id=doc.doc_id,
            file_name=doc.file_name,
            subject=doc.subject,
            page_count=doc.page_count,
            pages=pages,
        )

    @app.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
    async def delete_document(
        doc_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> DeleteDocumentResponse:
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer

        doc = store.get_document(doc_id, user_id=user.user_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        indexer.delete_document(doc_id, user_id=user.user_id)
        store.delete_document(doc_id, user_id=user.user_id)

        sb_storage: SupabaseStorageClient = app.state.supabase_storage
        if sb_storage.enabled and doc.storage_path:
            sb_storage.delete_object(doc.storage_path)
        pdf_path = Path(doc.file_path)
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)

        return DeleteDocumentResponse(
            status="deleted",
            doc_id=doc_id,
            file_name=doc.file_name,
        )

    @app.patch("/subjects/rename", response_model=RenameSubjectResponse)
    async def rename_subject(
        payload: RenameSubjectRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> RenameSubjectResponse:
        old_clean = payload.old_subject.strip()
        new_clean = payload.new_subject.strip()
        if not old_clean or not new_clean:
            raise HTTPException(
                status_code=400, detail="Both old_subject and new_subject are required."
            )

        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer

        if old_clean == new_clean:
            docs_count = len(
                store.list_documents(subject=old_clean, user_id=user.user_id)
            )
            return RenameSubjectResponse(
                status="unchanged",
                old_subject=old_clean,
                new_subject=new_clean,
                updated_documents=docs_count,
            )

        updated_docs = store.rename_subject(old_clean, new_clean, user_id=user.user_id)
        indexer.rename_subject(old_clean, new_clean, user_id=user.user_id)

        return RenameSubjectResponse(
            status="renamed",
            old_subject=old_clean,
            new_subject=new_clean,
            updated_documents=updated_docs,
        )

    @app.get("/conversations")
    async def list_conversations(
        user: AuthUser = Depends(get_current_user),
    ) -> List[Dict[str, Any]]:
        store: SQLiteStore = app.state.store
        return store.list_conversations(user.user_id)

    @app.post("/conversations")
    async def create_conversation(
        payload: ConversationCreateRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        conv_id = payload.conversation_id or str(uuid.uuid4())
        try:
            return store.upsert_conversation(
                conversation_id=conv_id,
                user_id=user.user_id,
                title=payload.title.strip(),
                subject=payload.subject,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/conversations/{conversation_id}")
    async def get_conversation(
        conversation_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        conv = store.get_conversation(conversation_id, user.user_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return conv

    @app.patch("/conversations/{conversation_id}")
    async def patch_conversation(
        conversation_id: str,
        payload: ConversationPatchRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        updated = store.update_conversation_meta(
            conversation_id=conversation_id,
            user_id=user.user_id,
            title=payload.title,
            pinned=payload.pinned,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return updated

    @app.delete("/conversations/{conversation_id}")
    async def delete_conversation(
        conversation_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        deleted = store.delete_conversation(conversation_id, user.user_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"status": "deleted", "conversation_id": conversation_id}

    @app.post("/chat")
    async def chat_stream(
        payload: ChatRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> StreamingResponse:
        agent_graph: AgenticRAGGraph = app.state.agent_graph
        _enforce_daily_quota(user.user_id)
        store: SQLiteStore = app.state.store

        conv_id = payload.conversation_id
        if conv_id:
            title = (
                payload.message[:41] + "…"
                if len(payload.message) > 44
                else payload.message
            )
            try:
                store.upsert_conversation(
                    conversation_id=conv_id,
                    user_id=user.user_id,
                    title=title,
                    subject=payload.subject,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            store.append_message(
                conversation_id=conv_id,
                user_id=user.user_id,
                role="user",
                content=payload.message,
            )

        async def event_generator():
            collected_traces: List[Dict[str, Any]] = []
            collected_citations: List[Dict[str, Any]] = []
            done_payload: Optional[Dict[str, Any]] = None

            async for event_type, data in agent_graph.stream_chat(
                query=payload.message,
                history=[{"role": m.role, "content": m.content} for m in payload.history],
                subject=payload.subject,
                doc_id=payload.doc_id,
                attached_doc_ids=payload.attached_doc_ids,
                mode=payload.mode,
                provider=payload.provider,
                study_mode=payload.study_mode,
                strict_grounding=payload.strict_grounding,
                user_id=user.user_id,
            ):
                if event_type == "trace":
                    collected_traces.append(data)
                elif event_type == "citations":
                    collected_citations = list(data.get("citations") or [])
                elif event_type == "done":
                    done_payload = data
                yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

            if done_payload is not None:
                ans = str(done_payload.get("answer") or "")
                scores = [
                    1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, float(c.get("rerank_score", 0.0))))))
                    for c in collected_citations
                    if c.get("rerank_score") is not None
                ]
                avg_conf = round(sum(scores) / len(scores), 3) if scores else 0.0
                is_grounded = bool(collected_citations) and ans != NOT_FOUND_MESSAGE
                if conv_id:
                    store.append_message(
                        conversation_id=conv_id,
                        user_id=user.user_id,
                        role="assistant",
                        content=ans,
                        citations=collected_citations,
                        traces=collected_traces,
                        model=done_payload.get("model"),
                        retries=int(done_payload.get("retries") or 0),
                    )
                store.log_study_activity(
                    user_id=user.user_id,
                    activity_type="chat",
                    subject=done_payload.get("target_subject") or payload.subject,
                    topic=payload.message[:100],
                    score=avg_conf if collected_citations else None,
                    metadata={
                        "grounded": is_grounded,
                        "citations_count": len(collected_citations),
                    },
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/shares", response_model=ShareResponse)
    async def create_share(
        payload: ShareCreateRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> ShareResponse:
        store: SQLiteStore = app.state.store
        if len(json.dumps(payload.messages, default=str)) > MAX_SHARE_BYTES:
            raise HTTPException(status_code=413, detail="Shared conversation is too large.")
        store.purge_expired_shares(user.user_id)
        if store.count_shares(user.user_id) >= MAX_SHARES_PER_USER:
            raise HTTPException(
                status_code=429,
                detail="Share limit reached. Delete an old share link first.",
            )
        share_id = secrets.token_urlsafe(16)
        expires_at = (
            (datetime.now(timezone.utc) + timedelta(days=payload.expires_in_days)).isoformat()
            if payload.expires_in_days
            else None
        )
        saved = store.save_share(
            share_id=share_id,
            title=payload.title.strip(),
            subject=payload.subject,
            messages=payload.messages,
            user_id=user.user_id,
            expires_at=expires_at,
        )
        return ShareResponse(**saved)

    @app.get("/shares", response_model=List[ShareSummary])
    async def list_my_shares(
        user: AuthUser = Depends(get_current_user),
    ) -> List[ShareSummary]:
        store: SQLiteStore = app.state.store
        store.purge_expired_shares(user.user_id)
        return [ShareSummary(**row) for row in store.list_share_summaries(user.user_id)]

    @app.delete("/shares/{share_id}")
    async def delete_share(
        share_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, str]:
        store: SQLiteStore = app.state.store
        if not store.delete_share(share_id, user.user_id):
            raise HTTPException(status_code=404, detail="Shared conversation not found.")
        return {"status": "deleted", "share_id": share_id}

    @app.get("/shares/{share_id}", response_model=ShareResponse)
    async def get_share(share_id: str) -> ShareResponse:
        store: SQLiteStore = app.state.store
        saved = store.get_share(share_id)
        if saved is None:
            raise HTTPException(status_code=404, detail="Shared conversation not found.")
        expires_at = saved.get("expires_at")
        if expires_at and datetime.fromisoformat(expires_at) < datetime.now(timezone.utc):
            raise HTTPException(status_code=410, detail="This shared link has expired.")
        return ShareResponse(**saved)

    @app.post("/flashcards", response_model=FlashcardsResponse)
    async def create_flashcards(
        payload: FlashcardsRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> FlashcardsResponse:
        _enforce_daily_quota(user.user_id)
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer
        reranker: CrossEncoderReranker = app.state.reranker
        router: LLMRouter = app.state.llm_router
        cfg_state: Settings = app.state.settings

        requested_subject = (payload.subject or "").strip()
        if requested_subject and requested_subject.lower() != "all":
            if not store.subject_exists(user.user_id, requested_subject):
                raise HTTPException(
                    status_code=404,
                    detail=f"Subject '{requested_subject}' was not found.",
                )

        result = await generate_flashcards_and_links(
            sqlite_store=store,
            indexer=indexer,
            reranker=reranker,
            llm_router=router,
            subject=payload.subject,
            doc_ids=payload.doc_ids,
            topic=payload.topic,
            count=payload.count,
            mode=payload.mode,
            provider=payload.provider,
            fast_full_doc_max_pages=cfg_state.fast_full_doc_max_pages,
            fast_full_doc_max_chars=cfg_state.fast_full_doc_max_chars,
            user_id=user.user_id,
        )
        if result.get("cards"):
            # Only count generations that produced cards against the daily quota/stats.
            store.log_study_activity(
                user_id=user.user_id,
                activity_type="flashcard_generate",
                subject=payload.subject or "all",
                topic=(payload.topic or "")[:100],
                score=None,
                metadata={"cards_count": len(result.get("cards", []))},
            )
        return FlashcardsResponse(**result)

    @app.get("/flashcards/decks")
    async def list_flashcard_decks(
        user: AuthUser = Depends(get_current_user),
    ) -> List[Dict[str, Any]]:
        store: SQLiteStore = app.state.store
        return store.list_flashcard_decks(user.user_id)

    @app.post("/flashcards/review")
    async def review_flashcard(
        payload: FlashcardReviewRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        return store.schedule_flashcard_review(
            user_id=user.user_id,
            card_id=payload.card_id,
            rating=payload.rating,
            subject=payload.subject,
            topic=payload.topic,
            front=payload.front,
        )

    @app.get("/flashcards/reviews")
    async def list_flashcard_reviews(
        user: AuthUser = Depends(get_current_user),
    ) -> List[Dict[str, Any]]:
        store: SQLiteStore = app.state.store
        return store.list_flashcard_reviews(user.user_id)

    @app.post("/quiz/generate")
    async def create_quiz(
        payload: QuizGenerateRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer
        reranker: CrossEncoderReranker = app.state.reranker
        router: LLMRouter = app.state.llm_router
        cfg_state: Settings = app.state.settings

        try:
            return await generate_quiz(
                sqlite_store=store,
                indexer=indexer,
                reranker=reranker,
                llm_router=router,
                subject=payload.subject,
                doc_ids=payload.doc_ids,
                topic=payload.topic,
                count=payload.count,
                mode=payload.mode,
                provider=payload.provider,
                fast_full_doc_max_pages=cfg_state.fast_full_doc_max_pages,
                fast_full_doc_max_chars=cfg_state.fast_full_doc_max_chars,
                user_id=user.user_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/quiz/grade")
    async def submit_quiz_grade(
        payload: QuizGradeRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        router: LLMRouter = app.state.llm_router
        try:
            return await grade_quiz(
                sqlite_store=store,
                llm_router=router,
                user_id=user.user_id,
                quiz_id=payload.quiz_id,
                answers=[a.model_dump() for a in payload.answers],
                mode=payload.mode,
                provider=payload.provider,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=str(exc.args[0]) if exc.args else "Quiz session not found."
            ) from exc

    @app.post("/study-activity")
    async def record_study_activity(
        payload: StudyActivityRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        if payload.activity_type == "quiz":
            # Quiz scores are recorded server-side by /quiz/grade; accepting them from
            # the client let anyone forge dashboard statistics.
            raise HTTPException(
                status_code=400,
                detail="Quiz activity is recorded automatically when a quiz is graded.",
            )
        return store.log_study_activity(
            user_id=user.user_id,
            activity_type=payload.activity_type,
            subject=payload.subject,
            topic=payload.topic,
            score=payload.score,
            metadata=payload.metadata,
        )

    @app.post("/feedback")
    async def submit_feedback(
        payload: FeedbackRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        return store.log_feedback(
            user_id=user.user_id,
            conversation_id=payload.conversation_id,
            message_id=payload.message_id,
            query=payload.query,
            retrieved_chunks=payload.retrieved_chunks,
            answer=payload.answer,
            rating=payload.rating,
            citation_confidence=payload.citation_confidence,
            grounded=payload.grounded,
        )

    @app.get("/feedback")
    async def list_user_feedback(
        user: AuthUser = Depends(get_current_user),
    ) -> List[Dict[str, Any]]:
        store: SQLiteStore = app.state.store
        return store.list_feedback(user.user_id)

    @app.get("/dashboard")
    async def get_dashboard(
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        summary = store.get_dashboard_summary(user.user_id)
        return {
            "user": {
                "user_id": user.user_id,
                "email": user.email,
                "display_name": user.display_name,
            },
            **summary,
        }


    @app.get("/citations")
    async def list_saved_citations(
        user: AuthUser = Depends(get_current_user),
    ) -> List[Dict[str, Any]]:
        store: SQLiteStore = app.state.store
        return store.list_saved_citations(user.user_id)

    @app.post("/citations")
    async def save_citation(
        payload: SavedCitationRequest,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        # Only the user's own documents can be cited; file name and subject come from the
        # stored document rather than the client, so a saved citation can't be spoofed.
        doc = store.get_document(payload.doc_id, user_id=user.user_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        cid = (payload.id or "").strip() or str(uuid.uuid4())
        return store.upsert_saved_citation(
            user_id=user.user_id,
            citation_id=cid,
            doc_id=doc.doc_id,
            file_name=doc.file_name,
            subject=doc.subject,
            page_number=payload.page_number,
            page_numbers=payload.page_numbers,
            section_heading=payload.section_heading,
            parent_id=payload.parent_id,
            child_id=payload.child_id,
            source_id=payload.source_id,
            rerank_score=payload.rerank_score,
            snippet=(payload.snippet or "")[:2000],
            query=(payload.query or "")[:500],
            saved_at=payload.saved_at,
        )

    @app.delete("/citations/{citation_id}")
    async def remove_saved_citation(
        citation_id: str,
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        deleted = store.delete_saved_citation(citation_id, user.user_id)
        return {"status": "deleted" if deleted else "not_found", "id": citation_id}


    @app.get("/quota")
    async def get_user_quota(
        user: AuthUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        store: SQLiteStore = app.state.store
        used = store.get_daily_quota_usage(user.user_id)
        using_byok = has_request_byok_keys()
        return {
            "used_today": used,
            "daily_limit": FREE_DAILY_QUOTA,
            "remaining": None if using_byok else max(0, FREE_DAILY_QUOTA - used),
            "using_byok": using_byok,
        }

    @app.get("/health", response_model=None)
    async def health_check(request: Request) -> Any:
        # Anonymous callers (uptime monitors, Render health checks) only learn that the
        # service is up. Deployment details are returned to signed-in users only.
        try:
            get_current_user(request)
        except HTTPException:
            return {"status": "ok"}
        store: SQLiteStore = app.state.store
        indexer: HybridIndexer = app.state.indexer
        cfg_state: Settings = app.state.settings

        stats = store.get_stats()
        qdrant_ready = indexer.client.collection_exists(indexer.collection_name)

        return HealthResponse(
            status="ok",
            documents_count=stats["documents_count"],
            parent_chunks_count=stats["parent_chunks_count"],
            child_chunks_count=stats["child_chunks_count"],
            qdrant_ready=qdrant_ready,
            embedding_model=cfg_state.embedding_model,
            enable_reranker=cfg_state.enable_reranker,
            reranker_model=cfg_state.reranker_model,
            llm_mode=cfg_state.llm_mode,
            providers={
                "groq_configured": _is_configured_key(cfg_state.groq_api_key),
                "gemini_configured": _is_configured_key(cfg_state.gemini_api_key),
                "ollama_host": cfg_state.ollama_host,
                "ollama_local_only": bool(
                    os.getenv("RENDER")
                    or os.getenv("RAILWAY_ENVIRONMENT")
                    or "localhost" in (cfg_state.ollama_host or "")
                    or "127.0.0.1" in (cfg_state.ollama_host or "")
                ),
                "is_cloud_deployment": bool(
                    os.getenv("RENDER") or os.getenv("RAILWAY_ENVIRONMENT")
                ),
                "jwt_secret_configured": bool(
                    (cfg_state.jwt_secret or os.getenv("JWT_SECRET") or "").strip()
                ),
                "database_mode": "supabase_postgres" if store.is_postgres else "sqlite",
                "supabase_storage_configured": bool(app.state.supabase_storage.enabled),
            },
        )

    return app


app = create_app()
