-- ============================================================================
-- VeriStudy AI V3 — Supabase PostgreSQL Schema (Free Tier Compatible)
-- ============================================================================
-- HOW TO USE:
-- 1. Open your Supabase project -> SQL Editor -> New Query
-- 2. Paste this entire file and click "Run"
-- 3. In Supabase -> Storage -> Create a new PRIVATE bucket named: study-pdfs
-- 4. Copy your Connection String (Session Pooler URI, port 6543 or 5432),
--    SUPABASE_URL, and SUPABASE_SERVICE_ROLE_KEY into Render Environment Vars.
-- ============================================================================

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS password_resets (
    email TEXT PRIMARY KEY,
    code_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subjects (
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, name)
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    file_name TEXT NOT NULL,
    subject TEXT NOT NULL,
    file_path TEXT NOT NULL,
    storage_path TEXT DEFAULT '',
    page_count INTEGER NOT NULL,
    scanned_pages TEXT NOT NULL DEFAULT '[]',
    ocr_pages TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]',
    ready_for_chat INTEGER NOT NULL DEFAULT 1,
    indexed_vectors INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ready_bm25',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'default',
    subject TEXT NOT NULL,
    file_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    page_numbers TEXT NOT NULL DEFAULT '[]',
    heading TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS child_chunks (
    child_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'default',
    subject TEXT NOT NULL,
    file_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    page_numbers TEXT NOT NULL DEFAULT '[]',
    heading TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    subject TEXT,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    traces_json TEXT NOT NULL DEFAULT '[]',
    model TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_citations (
    citation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    file_name TEXT NOT NULL,
    subject TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    page_numbers TEXT NOT NULL DEFAULT '[]',
    section_heading TEXT NOT NULL DEFAULT '',
    parent_id TEXT NOT NULL DEFAULT '',
    child_id TEXT NOT NULL DEFAULT '',
    source_id INTEGER NOT NULL DEFAULT 1,
    rerank_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    snippet TEXT NOT NULL DEFAULT '',
    query TEXT DEFAULT '',
    saved_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shares (
    share_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    subject TEXT,
    messages_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS flashcard_decks (
    deck_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    subject TEXT,
    topic TEXT,
    cards_json TEXT NOT NULL DEFAULT '[]',
    topic_links_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS flashcard_reviews (
    review_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    subject TEXT,
    topic TEXT,
    front TEXT,
    rating TEXT NOT NULL,
    ease_factor DOUBLE PRECISION NOT NULL DEFAULT 2.5,
    interval_days INTEGER NOT NULL DEFAULT 1,
    repetitions INTEGER NOT NULL DEFAULT 0,
    next_review_at TEXT NOT NULL,
    last_reviewed_at TEXT NOT NULL,
    UNIQUE(user_id, card_id)
);

CREATE TABLE IF NOT EXISTS quiz_sessions (
    quiz_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    subject TEXT,
    topic TEXT,
    questions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS study_activity (
    activity_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    activity_type TEXT NOT NULL,
    subject TEXT,
    topic TEXT,
    score DOUBLE PRECISION,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    conversation_id TEXT,
    message_id TEXT,
    query TEXT NOT NULL,
    retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
    answer TEXT NOT NULL,
    rating INTEGER NOT NULL,
    citation_confidence DOUBLE PRECISION,
    grounded INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

-- Performance indexes (scoped by user_id & subject for multi-user isolation)
CREATE INDEX IF NOT EXISTS idx_docs_user_subject ON documents(user_id, subject);
CREATE INDEX IF NOT EXISTS idx_parents_user_doc ON parent_chunks(user_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_parents_user_subject ON parent_chunks(user_id, subject);
CREATE INDEX IF NOT EXISTS idx_children_user_doc ON child_chunks(user_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_children_user_subject ON child_chunks(user_id, subject);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS idx_saved_cit_user ON saved_citations(user_id, saved_at);
CREATE INDEX IF NOT EXISTS idx_activity_user ON study_activity(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_reviews_user_due ON flashcard_reviews(user_id, next_review_at);
CREATE INDEX IF NOT EXISTS idx_quiz_user ON quiz_sessions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_user ON feedback(user_id, created_at);
