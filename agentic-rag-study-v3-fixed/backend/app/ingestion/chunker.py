from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Sequence

import tiktoken

from app.db.sqlite_store import ChildChunkRecord, ParentChunkRecord
from app.ingestion.parser import ParsedPage

logger = logging.getLogger(__name__)

_HEADING_LINE_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_OFFLINE_TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]")


class _OfflineFallbackEncoding:
    """Deterministic reversible fallback tokenizer used when tiktoken cache is offline."""

    def encode(self, text: str, disallowed_special=()) -> list[str]:
        return _OFFLINE_TOKEN_RE.findall(text)

    def decode(self, tokens: Sequence[str]) -> str:
        return "".join(tokens)


@dataclass
class ChunkingResult:
    """Output of parent-child chunking for a document."""

    parents: list[ParentChunkRecord]
    children: list[ChildChunkRecord]


class PagePinnedChunker:
    """
    Page-pinned Parent-Child chunker.

    - Parent chunks: up to `parent_chunk_tokens` (default 1,100), pinned strictly to a single page.
    - Child chunks: up to `child_chunk_tokens` (default 350) with `child_chunk_overlap` (default 50)
      tokens of overlap, linked via `parent_id`.
    - Contextual header `[Subject | File | Page N | Heading]` is prepended to every parent and child chunk.
    """

    def __init__(
        self,
        parent_chunk_tokens: int = 1100,
        child_chunk_tokens: int = 350,
        child_chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if child_chunk_overlap >= child_chunk_tokens:
            raise ValueError("child_chunk_overlap must be smaller than child_chunk_tokens")
        self.parent_chunk_tokens = parent_chunk_tokens
        self.child_chunk_tokens = child_chunk_tokens
        self.child_chunk_overlap = child_chunk_overlap
        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:
            logger.warning(
                "Could not load tiktoken encoding '%s' (%s); using offline fallback tokenizer.",
                encoding_name,
                exc,
            )
            self.encoding = _OfflineFallbackEncoding()

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))

    @staticmethod
    def format_header(subject: str, file_name: str, page_number: int, heading: str) -> str:
        clean_heading = (heading or "General").replace("\n", " ").strip()
        return f"[{subject} | {file_name} | Page {page_number} | {clean_heading}]"

    def chunk_pages(
        self,
        doc_id: str,
        pages: Sequence[ParsedPage],
        user_id: str = "default",
    ) -> ChunkingResult:
        all_parents: list[ParentChunkRecord] = []
        all_children: list[ChildChunkRecord] = []

        for page in pages:
            body = page.markdown_text.strip()
            if not body:
                continue

            parent_segments = self._split_into_parent_segments(
                text=body,
                subject=page.subject,
                file_name=page.file_name,
                page_number=page.page_number,
                default_heading=page.primary_heading,
            )

            for heading, parent_body in parent_segments:
                header = self.format_header(
                    subject=page.subject,
                    file_name=page.file_name,
                    page_number=page.page_number,
                    heading=heading,
                )
                parent_content = f"{header}\n{parent_body}".strip()
                parent_id = str(uuid.uuid4())
                parent_record = ParentChunkRecord(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    subject=page.subject,
                    file_name=page.file_name,
                    page_number=page.page_number,
                    page_numbers=[page.page_number],
                    heading=heading,
                    content=parent_content,
                    token_count=self.count_tokens(parent_content),
                    user_id=user_id,
                )
                all_parents.append(parent_record)

                child_bodies = self._split_into_child_bodies(
                    body=parent_body,
                    header=header,
                )
                for child_body in child_bodies:
                    child_content = f"{header}\n{child_body}".strip()
                    child_record = ChildChunkRecord(
                        child_id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        doc_id=doc_id,
                        subject=page.subject,
                        file_name=page.file_name,
                        page_number=page.page_number,
                        page_numbers=[page.page_number],
                        heading=heading,
                        content=child_content,
                        token_count=self.count_tokens(child_content),
                        user_id=user_id,
                    )
                    all_children.append(child_record)

        return ChunkingResult(parents=all_parents, children=all_children)

    def _split_into_parent_segments(
        self,
        text: str,
        subject: str,
        file_name: str,
        page_number: int,
        default_heading: str,
    ) -> list[tuple[str, str]]:
        """
        Split a single page's markdown into parent-sized segments without crossing page boundaries.
        Tracks section headings within the page and keeps each parent within `parent_chunk_tokens`.
        """
        blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
        if not blocks:
            return []

        segments: list[tuple[str, str]] = []
        current_blocks: list[str] = []
        current_heading = default_heading
        segment_heading = default_heading

        for block in blocks:
            first_line = block.splitlines()[0].strip()
            heading_match = _HEADING_LINE_RE.match(first_line)
            if heading_match:
                current_heading = heading_match.group(1).strip().strip("*_").strip() or current_heading
                if not current_blocks:
                    segment_heading = current_heading

            header = self.format_header(subject, file_name, page_number, segment_heading)
            header_tokens = self.count_tokens(header + "\n")
            max_body_tokens = max(128, self.parent_chunk_tokens - header_tokens)

            candidate_body = "\n\n".join(current_blocks + [block]) if current_blocks else block
            if self.count_tokens(candidate_body) <= max_body_tokens:
                current_blocks.append(block)
                continue

            if current_blocks:
                segments.append((segment_heading, "\n\n".join(current_blocks)))
                current_blocks = []
                segment_heading = current_heading

            # Check if the single block itself exceeds max_body_tokens
            single_header = self.format_header(subject, file_name, page_number, current_heading)
            single_max_body = max(128, self.parent_chunk_tokens - self.count_tokens(single_header + "\n"))
            if self.count_tokens(block) <= single_max_body:
                current_blocks = [block]
                segment_heading = current_heading
            else:
                for slice_text in self._slice_tokens(block, max_tokens=single_max_body, overlap=0):
                    segments.append((current_heading, slice_text))
                segment_heading = current_heading

        if current_blocks:
            segments.append((segment_heading, "\n\n".join(current_blocks)))

        return segments

    def _split_into_child_bodies(self, body: str, header: str) -> list[str]:
        header_tokens = self.count_tokens(header + "\n")
        max_body_tokens = max(64, self.child_chunk_tokens - header_tokens)
        overlap = min(self.child_chunk_overlap, max_body_tokens // 2)
        return self._slice_tokens(body, max_tokens=max_body_tokens, overlap=overlap)

    def _slice_tokens(self, text: str, max_tokens: int, overlap: int) -> list[str]:
        tokens = self.encoding.encode(text, disallowed_special=())
        if not tokens:
            return []
        if len(tokens) <= max_tokens:
            return [text.strip()]

        step = max(1, max_tokens - overlap)
        chunks: list[str] = []
        start = 0
        while start < len(tokens):
            end = min(len(tokens), start + max_tokens)
            decoded = self.encoding.decode(tokens[start:end]).strip()
            if decoded:
                chunks.append(decoded)
            if end >= len(tokens):
                break
            start += step
        return chunks
