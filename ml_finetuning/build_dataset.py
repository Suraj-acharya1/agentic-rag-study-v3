"""
Build clean retrieval (embedding_pairs.jsonl) and LLM SFT (llm_sft_dataset.jsonl)
datasets from local StudyRAG PDFs/documents and positive Thumbs-Up SQLite feedback.

Outputs inside --out-dir (default: ml_finetuning/data):
  - embedding_pairs.jsonl (all) + embedding_pairs_train.jsonl (85%) + embedding_pairs_eval.jsonl (15%)
  - llm_sft_dataset.jsonl (all) + llm_sft_train.jsonl (85%) + llm_sft_eval.jsonl (15%)
  - dataset_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.chunker import PagePinnedChunker  # noqa: E402
from app.ingestion.parser import SUPPORTED_EXTENSIONS, PDFParser  # noqa: E402

SYSTEM_SFT_PROMPT = (
    "You are StudyRAG, a rigorous university study assistant for CS/VTU engineering courses. "
    "Answer questions strictly from the provided numbered context passages, include concise definitions, "
    "key formulas or steps where relevant, and attach exact inline citations like [1] or [2]."
)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _split_sentences(text: str) -> list[str]:
    clean = _clean_text(text)
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s*\n+\s*", clean)
    return [p.strip(" -*\t") for p in parts if len(p.strip(" -*\t")) >= 24]


def _extract_key_phrase(heading: str, content: str) -> str:
    h = _clean_text(heading)
    if h and not re.match(r"^page\s+\d+$", h, re.IGNORECASE) and len(h) >= 4:
        return h[:90]
    m = re.search(
        r"\b([A-Z][A-Za-z0-9_-]{2,}(?:\s+[A-Z][A-Za-z0-9_-]{2,}){0,3})\b",
        content,
    )
    if m:
        return m.group(1).strip()
    words = re.findall(r"[A-Za-z0-9_-]{4,}", content)
    return " ".join(words[:4]) if words else "key syllabus concept"


def _synthesize_query_from_chunk(
    *,
    subject: str,
    file_name: str,
    heading: str,
    content: str,
    variant: int = 0,
) -> str:
    concept = _extract_key_phrase(heading, content)
    clean_subj = subject if subject and subject.lower() != "general" else Path(file_name).stem
    templates = [
        f"Explain {concept} in {clean_subj} with key points.",
        f"What are the core principles and definition of {concept}?",
        f"Write short VTU exam notes on {concept} ({clean_subj}).",
        f"Summarize {concept} and any formula or steps mentioned in {clean_subj}.",
    ]
    return templates[variant % len(templates)]


def _synthesize_grounded_sft_answer(
    *,
    concept: str,
    content: str,
    file_name: str,
    page_number: int,
) -> str:
    sentences = _split_sentences(content)
    lead = sentences[0] if sentences else _clean_text(content)[:220]
    bullets = sentences[1:4]
    lines = [
        f"### {concept}",
        "",
        f"{lead} [1]",
    ]
    if bullets:
        lines.append("")
        lines.append("**Key Exam Points:**")
        for b in bullets:
            lines.append(f"- {b[:220]} [1]")
    lines.append("")
    lines.append(f"*Source: {file_name} · p. {page_number}*")
    return "\n".join(lines)


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{4,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{4,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _pick_hard_negative(
    positive_idx: int,
    chunks: Sequence[dict[str, Any]],
) -> str:
    """
    Pick a nearby non-answer chunk (prefer same subject & different page, moderate lexical overlap
    below 0.45) to act as a strong contrastive hard negative.
    """
    if len(chunks) <= 1:
        return "Unrelated baseline administrative notice with no syllabus definition."

    pos = chunks[positive_idx]
    best_candidate: Optional[dict[str, Any]] = None
    best_score = -1.0

    for idx, cand in enumerate(chunks):
        if idx == positive_idx:
            continue
        if (
            cand["doc_id"] == pos["doc_id"]
            and cand["page_number"] == pos["page_number"]
            and cand["content"] == pos["content"]
        ):
            continue

        sim = _jaccard_tokens(pos["content"], cand["content"])
        if sim > 0.48:
            continue

        same_subj = 0.35 if cand["subject"] == pos["subject"] else 0.0
        same_doc_diff_page = (
            0.25
            if (cand["doc_id"] == pos["doc_id"] and cand["page_number"] != pos["page_number"])
            else 0.0
        )
        score = same_subj + same_doc_diff_page + sim
        if score > best_score:
            best_score = score
            best_candidate = cand

    if best_candidate is not None:
        return _clean_text(best_candidate["content"])[:900]

    fallback = chunks[(positive_idx + 1) % len(chunks)]
    return _clean_text(fallback["content"])[:900]


def _load_chunks_from_sqlite(sqlite_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read indexed child_chunks and positive Thumbs-Up feedback rows from SQLite."""
    if not sqlite_path.exists():
        return [], []

    conn = sqlite3.connect(str(sqlite_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        chunks: list[dict[str, Any]] = []
        if "child_chunks" in tables:
            rows = conn.execute(
                """
                SELECT child_id, doc_id, subject, file_name, page_number, heading, content
                FROM child_chunks
                ORDER BY doc_id ASC, page_number ASC
                """
            ).fetchall()
            for r in rows:
                txt = _clean_text(str(r["content"]))
                if len(txt) >= 40:
                    chunks.append(
                        {
                            "chunk_id": str(r["child_id"]),
                            "doc_id": str(r["doc_id"]),
                            "subject": str(r["subject"] or "General"),
                            "file_name": str(r["file_name"]),
                            "page_number": int(r["page_number"]),
                            "heading": str(r["heading"] or ""),
                            "content": txt,
                        }
                    )

        feedback_rows: list[dict[str, Any]] = []
        if "feedback" in tables:
            fb = conn.execute(
                """
                SELECT feedback_id, query, retrieved_chunks_json, answer, rating, grounded
                FROM feedback
                WHERE rating > 0
                ORDER BY created_at DESC
                """
            ).fetchall()
            for r in fb:
                try:
                    retrieved = json.loads(r["retrieved_chunks_json"] or "[]")
                except Exception:
                    retrieved = []
                feedback_rows.append(
                    {
                        "feedback_id": str(r["feedback_id"]),
                        "query": _clean_text(str(r["query"])),
                        "retrieved_chunks": retrieved if isinstance(retrieved, list) else [],
                        "answer": str(r["answer"] or "").strip(),
                        "grounded": bool(r["grounded"]),
                    }
                )
        return chunks, feedback_rows
    finally:
        conn.close()


def _parse_local_pdfs_directory(
    pdfs_dir: Path,
    gemini_api_key: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Parse local study files in backend/data/pdfs/ into chunks."""
    if not pdfs_dir.exists():
        return []

    parser = PDFParser(
        max_pages=250,
        fast_extract_threshold=60,
        gemini_api_key=gemini_api_key,
    )
    chunker = PagePinnedChunker(
        parent_chunk_tokens=1100,
        child_chunk_tokens=350,
        child_chunk_overlap=50,
    )

    chunks: list[dict[str, Any]] = []
    files = sorted(
        p
        for p in pdfs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for file_path in files:
        # Infer subject from parent subfolder if organized into subfolders, else stem prefix
        rel_parts = file_path.relative_to(pdfs_dir).parts
        inferred_subject = rel_parts[0] if len(rel_parts) > 1 else "General"
        doc_id = hashlib.md5(str(file_path).encode("utf-8")).hexdigest()[:12]
        try:
            parsed = parser.parse(
                pdf_path=file_path,
                subject=inferred_subject,
                file_name=file_path.name,
            )
            chunked = chunker.chunk_pages(doc_id=doc_id, pages=parsed.pages)
            for child in chunked.children:
                txt = _clean_text(child.content)
                if len(txt) >= 40:
                    chunks.append(
                        {
                            "chunk_id": child.child_id,
                            "doc_id": child.doc_id,
                            "subject": child.subject,
                            "file_name": child.file_name,
                            "page_number": child.page_number,
                            "heading": child.heading,
                            "content": txt,
                        }
                    )
        except Exception as exc:
            print(f"[warn] Skipping {file_path.name}: {exc}", file=sys.stderr)
    return chunks


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _split_train_eval(
    items: list[dict[str, Any]],
    eval_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, list(shuffled)
    eval_n = max(1, round(len(shuffled) * eval_ratio))
    if eval_n >= len(shuffled):
        eval_n = 1
    return shuffled[eval_n:], shuffled[:eval_n]


def build_datasets(
    *,
    pdfs_dir: Path,
    sqlite_path: Path,
    out_dir: Path,
    eval_ratio: float = 0.15,
    seed: int = 42,
    max_pairs_per_doc: int = 24,
    gemini_api_key: Optional[str] = None,
) -> dict[str, Any]:
    sqlite_chunks, thumbs_up_feedback = _load_chunks_from_sqlite(sqlite_path)
    file_chunks = _parse_local_pdfs_directory(pdfs_dir, gemini_api_key=gemini_api_key)

    # Merge unique chunks preferring SQLite subject metadata when present
    chunk_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    for ch in file_chunks + sqlite_chunks:
        sig = ch["content"][:120]
        key = (ch["file_name"], int(ch["page_number"]), sig)
        chunk_by_key[key] = ch
    all_chunks = list(chunk_by_key.values())

    embedding_pairs: list[dict[str, Any]] = []
    llm_sft_records: list[dict[str, Any]] = []
    seen_queries: set[str] = set()

    # 1. Export positive Thumbs-Up feedback rows from SQLite first (highest signal!)
    for fb in thumbs_up_feedback:
        query = fb["query"]
        answer = fb["answer"]
        retrieved = fb["retrieved_chunks"]
        if not query or not answer:
            continue

        context_lines: list[str] = []
        top_positive_text = ""
        top_doc_id = ""
        top_file = "study_notes.pdf"
        top_page = 1

        for idx, rc in enumerate(retrieved[:4], start=1):
            if not isinstance(rc, dict):
                continue
            snippet = _clean_text(str(rc.get("snippet") or rc.get("content") or ""))
            if not snippet:
                continue
            fname = str(rc.get("file_name") or "document.pdf")
            pnum = int(rc.get("page_number") or 1)
            context_lines.append(f"[{idx}] ({fname}, Page {pnum}): {snippet}")
            if idx == 1:
                top_positive_text = snippet
                top_doc_id = str(rc.get("doc_id") or "")
                top_file = fname
                top_page = pnum

        if top_positive_text:
            neg_pool = all_chunks if all_chunks else [
                {
                    "doc_id": "synthetic-neg",
                    "subject": "General",
                    "page_number": top_page + 2,
                    "content": "General administrative exam timetable with room allocation notices.",
                }
            ]
            # Pick a chunk that does not match top_positive_text
            hard_neg = next(
                (
                    _clean_text(c["content"])[:900]
                    for c in neg_pool
                    if _jaccard_tokens(top_positive_text, c["content"]) < 0.4
                ),
                "Unrelated course logistics and semester calendar note.",
            )
            embedding_pairs.append(
                {
                    "query": query,
                    "positive": top_positive_text[:1000],
                    "hard_negative": hard_neg,
                    "doc_id": top_doc_id,
                    "file_name": top_file,
                    "page_number": top_page,
                    "subject": "Feedback",
                    "source": "thumbs_up_feedback",
                }
            )
            seen_queries.add(query.lower())

        ctx_block = "\n".join(context_lines) if context_lines else "[1] (Notes, Page 1): Grounded study material."
        llm_sft_records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_SFT_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{ctx_block}\n\nQuestion: {query}",
                    },
                    {"role": "assistant", "content": answer},
                ],
                "source": "thumbs_up_feedback",
                "file_name": top_file,
                "page_number": top_page,
            }
        )

    # 2. Synthesize grounded pairs from PDF/Doc chunks
    per_doc_counts: dict[str, int] = {}
    for idx, ch in enumerate(all_chunks):
        did = ch["doc_id"]
        count_for_doc = per_doc_counts.get(did, 0)
        if count_for_doc >= max_pairs_per_doc:
            continue

        query = _synthesize_query_from_chunk(
            subject=ch["subject"],
            file_name=ch["file_name"],
            heading=ch["heading"],
            content=ch["content"],
            variant=idx,
        )
        if query.lower() in seen_queries:
            query = f"{query} (p. {ch['page_number']})"
        seen_queries.add(query.lower())
        per_doc_counts[did] = count_for_doc + 1

        hard_neg = _pick_hard_negative(idx, all_chunks)
        embedding_pairs.append(
            {
                "query": query,
                "positive": ch["content"][:1000],
                "hard_negative": hard_neg,
                "doc_id": ch["doc_id"],
                "file_name": ch["file_name"],
                "page_number": ch["page_number"],
                "subject": ch["subject"],
                "source": "pdf_chunk",
            }
        )

        concept = _extract_key_phrase(ch["heading"], ch["content"])
        sft_answer = _synthesize_grounded_sft_answer(
            concept=concept,
            content=ch["content"],
            file_name=ch["file_name"],
            page_number=ch["page_number"],
        )
        ctx_line = f"[1] ({ch['file_name']}, Page {ch['page_number']}): {ch['content'][:1200]}"
        llm_sft_records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_SFT_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{ctx_line}\n\nQuestion: {query}",
                    },
                    {"role": "assistant", "content": sft_answer},
                ],
                "source": "pdf_chunk",
                "doc_id": ch["doc_id"],
                "file_name": ch["file_name"],
                "page_number": ch["page_number"],
                "subject": ch["subject"],
            }
        )

    emb_train, emb_eval = _split_train_eval(embedding_pairs, eval_ratio, seed)
    sft_train, sft_eval = _split_train_eval(llm_sft_records, eval_ratio, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "embedding_pairs.jsonl", embedding_pairs)
    _write_jsonl(out_dir / "embedding_pairs_train.jsonl", emb_train)
    _write_jsonl(out_dir / "embedding_pairs_eval.jsonl", emb_eval)

    _write_jsonl(out_dir / "llm_sft_dataset.jsonl", llm_sft_records)
    _write_jsonl(out_dir / "llm_sft_train.jsonl", sft_train)
    _write_jsonl(out_dir / "llm_sft_eval.jsonl", sft_eval)

    stats = {
        "total_chunks_scanned": len(all_chunks),
        "thumbs_up_feedback_exported": len(thumbs_up_feedback),
        "embedding_pairs_total": len(embedding_pairs),
        "embedding_pairs_train": len(emb_train),
        "embedding_pairs_eval": len(emb_eval),
        "llm_sft_total": len(llm_sft_records),
        "llm_sft_train": len(sft_train),
        "llm_sft_eval": len(sft_eval),
        "eval_ratio": eval_ratio,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build retrieval & LLM SFT JSONL datasets from PDFs and Thumbs-Up SQLite feedback."
    )
    parser.add_argument(
        "--pdfs-dir",
        type=Path,
        default=BACKEND_DIR / "data" / "pdfs",
        help="Path to local PDFs/documents directory.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=BACKEND_DIR / "data" / "metadata.db",
        help="Path to StudyRAG SQLite metadata.db.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for JSONL datasets.",
    )
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-doc", type=int, default=24)
    args = parser.parse_args()

    stats = build_datasets(
        pdfs_dir=args.pdfs_dir,
        sqlite_path=args.sqlite_path,
        out_dir=args.out_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        max_pairs_per_doc=args.max_pairs_per_doc,
        gemini_api_key=os.environ.get("GEMINI_API_KEY"),
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
