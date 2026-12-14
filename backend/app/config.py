from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    ollama_host: str = "http://localhost:11434"
    embedding_provider: str = "local"  # local | gemini
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    data_dir: Path = BACKEND_DIR / "data"
    database_url: Optional[str] = None
    supabase_url: Optional[str] = None
    supabase_service_role_key: Optional[str] = None
    supabase_storage_bucket: str = "study-pdfs"
    qdrant_mode: str = "local"  # local | cloud
    qdrant_path: Optional[Path] = None
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    sqlite_path: Optional[Path] = None
    pdf_storage_dir: Optional[Path] = None

    # Interactive API docs / OpenAPI schema are disabled in production (set ENABLE_API_DOCS=true locally).
    enable_api_docs: bool = False

    auth_required: bool = True
    jwt_secret: Optional[str] = None
    jwt_expire_hours: int = 24
    jwt_remember_days: int = 30
    resend_api_key: Optional[str] = None
    brevo_api_key: Optional[str] = None
    mail_from_email: str = "noreply@studyrag.app"
    rate_limit_default: str = "120/minute"
    rate_limit_auth: str = "20/minute"

    qdrant_collection: str = "rag_child_chunks"
    parent_chunk_tokens: int = 1100
    child_chunk_tokens: int = 350
    child_chunk_overlap: int = 50
    rrf_k: int = 60
    # Minimum cosine similarity for dense-only hits (0 disables). Calibrate with your
    # eval set; ~0.5 worked for gemini-embedding-001 in manual tests.
    min_dense_score: float = 0.0
    max_pdf_pages: int = 250
    max_upload_mb: int = 100
    fast_pdf_extract_threshold: int = 60
    gemini_embed_max_retries: int = 5
    gemini_embed_batch_delay_s: float = 0.35

    llm_mode: str = "auto"  # auto | cloud | offline
    fast_groq_models: str = "openai/gpt-oss-20b"
    fast_gemini_models: str = "gemini-3.5-flash-lite,gemini-3.8-flash"
    smart_groq_models: str = "openai/gpt-oss-120b"
    smart_gemini_models: str = "gemini-3.8-flash,gemini-3.5-flash-lite"
    ollama_model: str = "qwen3:8b"
    enable_reranker: bool = False
    enable_llm_rerank: bool = True
    enable_startup_warmup: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_candidate_k: int = 15
    reranker_top_k: int = 8
    fast_full_doc_max_pages: int = 20
    fast_full_doc_max_chars: int = 20000
    retrieval_timeout_s: float = 10.0
    max_crag_retries: int = 2
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def parsed_allowed_origins(self) -> list[str]:
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return origins or ["http://localhost:3000"]

    @property
    def resolved_data_dir(self) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path

    @property
    def resolved_qdrant_path(self) -> Path:
        if self.qdrant_path is not None:
            path = Path(self.qdrant_path)
            return path if path.is_absolute() else BACKEND_DIR / path
        return self.resolved_data_dir / "qdrant"

    @property
    def resolved_sqlite_path(self) -> Path:
        if self.sqlite_path is not None:
            path = Path(self.sqlite_path)
            return path if path.is_absolute() else BACKEND_DIR / path
        return self.resolved_data_dir / "metadata.db"

    @property
    def resolved_pdf_storage_dir(self) -> Path:
        if self.pdf_storage_dir is not None:
            path = Path(self.pdf_storage_dir)
            return path if path.is_absolute() else BACKEND_DIR / path
        return self.resolved_data_dir / "pdfs"

    def ensure_directories(self) -> None:
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        if self.qdrant_mode.strip().lower() != "cloud":
            self.resolved_qdrant_path.mkdir(parents=True, exist_ok=True)
        self.resolved_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.resolved_pdf_storage_dir.mkdir(parents=True, exist_ok=True)
