from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import fitz  # PyMuPDF
import httpx
import pymupdf4llm

from app.agent.llm_router import _is_configured_key, sanitize_error_message

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".pptx",
    ".docx",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MIME_BY_EXTENSION = {
    ".pdf": "application/pdf",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

OCRCallable = Callable[[bytes], str]


@dataclass
class ParsedPage:
    """Extracted markdown and metadata for a single 1-indexed PDF page."""

    page_number: int
    file_name: str
    subject: str
    markdown_text: str
    headings: list[str]
    primary_heading: str
    is_scanned: bool = False
    ocr_applied: bool = False
    is_empty: bool = False
    warning: Optional[str] = None


@dataclass
class ParsedDocument:
    """Result of parsing an entire PDF document page by page."""

    file_name: str
    subject: str
    page_count: int
    pages: list[ParsedPage] = field(default_factory=list)
    scanned_pages: list[int] = field(default_factory=list)
    ocr_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class PDFPageLimitError(ValueError):
    """Raised when an uploaded document exceeds the maximum permitted page/slide count."""

    def __init__(self, page_count: int, max_pages: int, label: str = "PDF") -> None:
        self.page_count = page_count
        self.max_pages = max_pages
        super().__init__(
            f"{label} has {page_count} pages. Maximum allowed is {max_pages} pages per file."
        )


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


class FileSizeLimitError(ValueError):
    """Raised when an uploaded file exceeds the permitted byte size."""


class PDFParser:
    """
    Multi-format page/slide-pinned parser supporting:
    - PDF (PyMuPDF4LLM, fast blocks mode >60 pages, OCR fallback)
    - PPTX (python-pptx slide-by-slide + speaker notes + tables)
    - DOCX (python-docx paragraphs, headings, tables, page-break/logical pagination)
    - TXT / MD (UTF-8 heading-aware logical pagination)
    - Images (.png, .jpg, .jpeg, .webp via Gemini Vision + RapidOCR/Tesseract fallback)
    """

    def __init__(
        self,
        min_text_chars: int = 25,
        ocr_dpi: int = 200,
        ocr_fn: Optional[OCRCallable] = None,
        max_pages: int = 250,
        fast_extract_threshold: int = 60,
        gemini_api_key: Optional[str] = None,
        vision_models: Sequence[str] = ("gemini-3.8-flash", "gemini-2.5-flash"),
        vision_timeout_s: float = 10.0,
        max_image_width: int = 1280,
        logical_page_chars: int = 3500,
    ) -> None:
        self.min_text_chars = min_text_chars
        self.ocr_dpi = ocr_dpi
        self._custom_ocr_fn = ocr_fn
        self.max_pages = max_pages
        self.fast_extract_threshold = fast_extract_threshold
        self.gemini_api_key = gemini_api_key
        self.vision_models = tuple(vision_models)
        self.vision_timeout_s = max(1.0, float(vision_timeout_s))
        self.max_image_width = max(320, int(max_image_width))
        self.logical_page_chars = max(800, logical_page_chars)
        self._rapidocr_engine = None
        self._rapidocr_checked = False

    def parse(
        self,
        pdf_path: Path | str,
        subject: str,
        file_name: Optional[str] = None,
        fast_mode: bool = False,
    ) -> ParsedDocument:
        path = Path(pdf_path)
        resolved_name = file_name or path.name
        ext = Path(resolved_name).suffix.lower() or path.suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{ext}'. Allowed: PDF, PPTX, DOCX, TXT, MD, PNG, JPG, JPEG, WEBP."
            )

        if ext == ".pdf":
            return self._parse_pdf(
                path=path,
                subject=subject,
                resolved_name=resolved_name,
                fast_mode=fast_mode,
            )
        if ext == ".pptx":
            return self._parse_pptx(path=path, subject=subject, resolved_name=resolved_name)
        if ext == ".docx":
            return self._parse_docx(path=path, subject=subject, resolved_name=resolved_name)
        if ext in {".txt", ".md"}:
            return self._parse_text_or_markdown(
                path=path, subject=subject, resolved_name=resolved_name
            )
        return self._parse_image(
            path=path, subject=subject, resolved_name=resolved_name, ext=ext
        )

    def _parse_pdf(
        self,
        path: Path,
        subject: str,
        resolved_name: str,
        fast_mode: bool = False,
    ) -> ParsedDocument:
        with fitz.open(str(path)) as doc:
            page_count = len(doc)
            if page_count > self.max_pages:
                raise PDFPageLimitError(page_count, self.max_pages)

            # Fast page.get_text("text") preserves 1-indexed pages cleanly in <100ms
            raw_pages = self._extract_fast_text_pages(doc)
            # Detect whether this PDF is mostly scanned/image-only vs digital text
            sample_slice = raw_pages[: min(8, len(raw_pages))]
            digital_pages_in_sample = sum(
                1 for txt in sample_slice if len(_ALNUM_RE.findall(txt or "")) >= self.min_text_chars
            )
            pdf_is_mostly_scanned = (
                len(sample_slice) > 0 and digital_pages_in_sample == 0
            )
            max_scanned_ocr_pages = 25 if fast_mode else 60
            ocr_attempts_used = 0

            parsed_pages: list[ParsedPage] = []
            scanned_pages: list[int] = []
            ocr_pages: list[int] = []
            warnings: list[str] = []
            active_heading = "General"

            for idx in range(page_count):
                page_number = idx + 1  # Strict 1-indexed page number
                page = doc[idx]
                md_text = (raw_pages[idx] or "").strip()

                meaningful_chars = len(_ALNUM_RE.findall(md_text))
                has_images = len(page.get_images(full=True)) > 0
                has_drawings = len(page.get_drawings()) > 0
                looks_scanned_or_empty = meaningful_chars < self.min_text_chars

                is_scanned = False
                ocr_applied = False
                is_empty = False
                warning: Optional[str] = None

                if looks_scanned_or_empty:
                    if has_images or has_drawings:
                        is_scanned = True
                        scanned_pages.append(page_number)
                        # For digital-text PDFs in fast_mode, skip slow OCR on occasional diagram pages.
                        # For scanned/image-only PDFs, run RapidOCR on the first 25 pages so chat actually works!
                        if fast_mode and page_count > 1 and not pdf_is_mostly_scanned:
                            ocr_text, ocr_ok, ocr_err = (
                                "",
                                False,
                                "Fast ingestion skipped slow OCR on diagram/image page.",
                            )
                        elif pdf_is_mostly_scanned and ocr_attempts_used >= max_scanned_ocr_pages:
                            ocr_text, ocr_ok, ocr_err = (
                                "",
                                False,
                                f"Scanned PDF OCR capped at first {max_scanned_ocr_pages} pages for fast indexing.",
                            )
                        else:
                            ocr_attempts_used += 1
                            ocr_text, ocr_ok, ocr_err = self._run_ocr(page)
                        if ocr_ok and len(_ALNUM_RE.findall(ocr_text)) >= self.min_text_chars:
                            md_text = ocr_text.strip()
                            ocr_applied = True
                            ocr_pages.append(page_number)
                        elif ocr_ok and ocr_text.strip():
                            md_text = ocr_text.strip()
                            ocr_applied = True
                            ocr_pages.append(page_number)
                        else:
                            warning = (
                                f"Page {page_number} appears scanned; "
                                f"{ocr_err or 'OCR extracted insufficient text.'}"
                            )
                            warnings.append(warning)
                    else:
                        is_empty = meaningful_chars == 0
                        if is_empty:
                            is_scanned = True
                            scanned_pages.append(page_number)
                            warning = f"Page {page_number} contains no extractable text."
                            warnings.append(warning)

                headings = self._extract_headings(md_text)
                if headings:
                    primary_heading = headings[0]
                    active_heading = headings[-1]
                else:
                    primary_heading = active_heading

                parsed_pages.append(
                    ParsedPage(
                        page_number=page_number,
                        file_name=resolved_name,
                        subject=subject,
                        markdown_text=md_text,
                        headings=headings if headings else [primary_heading],
                        primary_heading=primary_heading,
                        is_scanned=is_scanned,
                        ocr_applied=ocr_applied,
                        is_empty=is_empty,
                        warning=warning,
                    )
                )

        return ParsedDocument(
            file_name=resolved_name,
            subject=subject,
            page_count=page_count,
            pages=parsed_pages,
            scanned_pages=scanned_pages,
            ocr_pages=ocr_pages,
            warnings=warnings,
        )

    def _paginate_blocks(
        self,
        blocks: Sequence[str],
        subject: str,
        resolved_name: str,
    ) -> ParsedDocument:
        """Group markdown blocks into logical 1-indexed pages respecting explicit page breaks."""
        page_texts: list[str] = []
        current_blocks: list[str] = []
        current_chars = 0

        for block in blocks:
            if block == "\f":
                if current_blocks:
                    page_texts.append("\n\n".join(current_blocks).strip())
                    current_blocks = []
                    current_chars = 0
                continue
            cleaned = block.strip()
            if not cleaned:
                continue
            if current_blocks and (current_chars + len(cleaned) > self.logical_page_chars):
                page_texts.append("\n\n".join(current_blocks).strip())
                current_blocks = [cleaned]
                current_chars = len(cleaned)
            else:
                current_blocks.append(cleaned)
                current_chars += len(cleaned) + 2

        if current_blocks:
            page_texts.append("\n\n".join(current_blocks).strip())

        if not page_texts:
            page_texts = [""]

        if len(page_texts) > self.max_pages:
            raise PDFPageLimitError(len(page_texts), self.max_pages, label="Document")

        parsed_pages: list[ParsedPage] = []
        warnings: list[str] = []
        active_heading = "General"
        for idx, md_text in enumerate(page_texts, start=1):
            is_empty = len(_ALNUM_RE.findall(md_text)) == 0
            headings = self._extract_headings(md_text)
            if headings:
                primary_heading = headings[0]
                active_heading = headings[-1]
            else:
                primary_heading = active_heading
            warning = f"Page {idx} contains no extractable text." if is_empty else None
            if warning:
                warnings.append(warning)
            parsed_pages.append(
                ParsedPage(
                    page_number=idx,
                    file_name=resolved_name,
                    subject=subject,
                    markdown_text=md_text,
                    headings=headings if headings else [primary_heading],
                    primary_heading=primary_heading,
                    is_empty=is_empty,
                    warning=warning,
                )
            )

        return ParsedDocument(
            file_name=resolved_name,
            subject=subject,
            page_count=len(parsed_pages),
            pages=parsed_pages,
            warnings=warnings,
        )

    @staticmethod
    def _table_rows_to_markdown(rows: list[list[str]]) -> str:
        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        normalized = [
            [cell.replace("\n", " ").replace("|", "\\|").strip() for cell in r]
            + [""] * (col_count - len(r))
            for r in rows
        ]
        header = "| " + " | ".join(normalized[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
        return "\n".join([header, sep, *body])

    def _parse_pptx(
        self,
        path: Path,
        subject: str,
        resolved_name: str,
    ) -> ParsedDocument:
        from pptx import Presentation

        prs = Presentation(str(path))
        slide_count = len(prs.slides)
        if slide_count > self.max_pages:
            raise PDFPageLimitError(slide_count, self.max_pages, label="Presentation")

        parsed_pages: list[ParsedPage] = []
        warnings: list[str] = []
        active_heading = "Slide Overview"

        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            title_shape = getattr(slide.shapes, "title", None)
            title_text = (
                title_shape.text.strip()
                if title_shape is not None and getattr(title_shape, "has_text_frame", False)
                else ""
            )
            if title_text:
                parts.append(f"# {title_text}")

            for shape in slide.shapes:
                if shape is title_shape:
                    continue
                if getattr(shape, "has_text_frame", False):
                    lines = [
                        p.text.strip()
                        for p in shape.text_frame.paragraphs
                        if p.text and p.text.strip()
                    ]
                    if lines:
                        parts.append("\n".join(lines))
                if getattr(shape, "has_table", False):
                    rows = [
                        [cell.text.strip() for cell in row.cells]
                        for row in shape.table.rows
                    ]
                    md_table = self._table_rows_to_markdown(rows)
                    if md_table:
                        parts.append(md_table)

            if getattr(slide, "has_notes_slide", False):
                notes_frame = getattr(slide.notes_slide, "notes_text_frame", None)
                notes_text = (notes_frame.text or "").strip() if notes_frame else ""
                if notes_text:
                    parts.append(f"### Speaker Notes\n{notes_text}")

            md_text = "\n\n".join(parts).strip()
            is_empty = len(_ALNUM_RE.findall(md_text)) == 0
            warning = (
                f"Slide {idx} contains no extractable text." if is_empty else None
            )
            if warning:
                warnings.append(warning)

            headings = self._extract_headings(md_text)
            if headings:
                primary_heading = headings[0]
                active_heading = headings[-1]
            else:
                primary_heading = title_text or f"Slide {idx}" if md_text else active_heading

            parsed_pages.append(
                ParsedPage(
                    page_number=idx,
                    file_name=resolved_name,
                    subject=subject,
                    markdown_text=md_text,
                    headings=headings if headings else [primary_heading],
                    primary_heading=primary_heading,
                    is_empty=is_empty,
                    warning=warning,
                )
            )

        if not parsed_pages:
            parsed_pages.append(
                ParsedPage(
                    page_number=1,
                    file_name=resolved_name,
                    subject=subject,
                    markdown_text="",
                    headings=["General"],
                    primary_heading="General",
                    is_empty=True,
                    warning="Presentation has 0 slides.",
                )
            )

        return ParsedDocument(
            file_name=resolved_name,
            subject=subject,
            page_count=len(parsed_pages),
            pages=parsed_pages,
            warnings=warnings,
        )

    def _parse_docx(
        self,
        path: Path,
        subject: str,
        resolved_name: str,
    ) -> ParsedDocument:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = Document(str(path))
        blocks: list[str] = []

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                # Detect explicit page break runs inside the paragraph
                has_page_break = any(
                    br.get(qn("w:type")) == "page"
                    for br in child.findall(".//" + qn("w:br"))
                )
                text = para.text.strip()
                style_name = (para.style.name or "").lower() if para.style else ""
                if text:
                    if "title" in style_name or "heading 1" in style_name:
                        blocks.append(f"# {text}")
                    elif "heading 2" in style_name:
                        blocks.append(f"## {text}")
                    elif "heading" in style_name:
                        blocks.append(f"### {text}")
                    elif "list" in style_name:
                        blocks.append(f"- {text}")
                    else:
                        blocks.append(text)
                if has_page_break:
                    blocks.append("\f")
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in table.rows
                ]
                md_table = self._table_rows_to_markdown(rows)
                if md_table:
                    blocks.append(md_table)

        return self._paginate_blocks(blocks, subject=subject, resolved_name=resolved_name)

    def _parse_text_or_markdown(
        self,
        path: Path,
        subject: str,
        resolved_name: str,
    ) -> ParsedDocument:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        blocks = [b.strip() for b in re.split(r"\n{2,}", normalized) if b.strip()]
        return self._paginate_blocks(blocks, subject=subject, resolved_name=resolved_name)

    def _resize_image_if_needed(
        self,
        img_bytes: bytes,
        ext: str,
        default_mime: str,
    ) -> tuple[bytes, str]:
        """Resize oversized images to <= max_image_width (default 1280px) before Vision/OCR."""
        try:
            from PIL import Image

            with Image.open(io.BytesIO(img_bytes)) as img:
                if img.width <= self.max_image_width:
                    return img_bytes, default_mime
                ratio = self.max_image_width / float(img.width)
                new_height = max(1, int(round(img.height * ratio)))
                resized = img.resize(
                    (self.max_image_width, new_height),
                    Image.Resampling.LANCZOS,
                )
                out = io.BytesIO()
                if ext in {".jpg", ".jpeg"}:
                    if resized.mode in ("RGBA", "P", "LA"):
                        resized = resized.convert("RGB")
                    resized.save(out, format="JPEG", quality=88, optimize=True)
                    return out.getvalue(), "image/jpeg"
                if ext == ".webp":
                    resized.save(out, format="WEBP", quality=88)
                    return out.getvalue(), "image/webp"
                resized.save(out, format="PNG", optimize=True)
                return out.getvalue(), "image/png"
        except Exception as exc:
            logger.debug("Image resize skipped (%s); using original bytes.", exc)
            return img_bytes, default_mime

    def _parse_image(
        self,
        path: Path,
        subject: str,
        resolved_name: str,
        ext: str,
    ) -> ParsedDocument:
        raw_bytes = path.read_bytes()
        default_mime = MIME_BY_EXTENSION.get(ext, "image/png")
        img_bytes, mime_type = self._resize_image_if_needed(
            raw_bytes, ext=ext, default_mime=default_mime
        )
        extracted = ""
        ocr_applied = False
        warnings: list[str] = []
        page_warning: Optional[str] = None

        if self._custom_ocr_fn is not None:
            try:
                extracted = (self._custom_ocr_fn(img_bytes) or "").strip()
                ocr_applied = bool(extracted)
            except Exception as exc:
                page_warning = sanitize_error_message(
                    f"Image extraction failed: {exc}",
                    secrets=(self.gemini_api_key,),
                )
                warnings.append(page_warning)
        else:
            if _is_configured_key(self.gemini_api_key):
                vision_text, vision_err = self._run_gemini_vision(img_bytes, mime_type)
                if vision_text:
                    extracted = vision_text.strip()
                    ocr_applied = True
                elif vision_err:
                    logger.warning("Gemini Vision fallback to local OCR: %s", vision_err)

            if not extracted:
                ocr_text, ocr_ok, ocr_err = self._run_ocr_bytes(img_bytes)
                if ocr_ok and ocr_text.strip():
                    extracted = ocr_text.strip()
                    ocr_applied = True
                else:
                    page_warning = sanitize_error_message(
                        ocr_err or "Vision/OCR unavailable; saved placeholder note.",
                        secrets=(self.gemini_api_key,),
                    )
                    warnings.append(page_warning)
                    stem = Path(resolved_name).stem.replace("_", " ").replace("-", " ").strip() or resolved_name
                    extracted = (
                        f"# {stem}\n\n"
                        f"Uploaded study image `{resolved_name}` under `{subject}`. "
                        "Text extraction timed out or Vision OCR is unavailable offline."
                    )

        headings = self._extract_headings(extracted)
        primary_heading = headings[0] if headings else Path(resolved_name).stem

        page = ParsedPage(
            page_number=1,
            file_name=resolved_name,
            subject=subject,
            markdown_text=extracted,
            headings=headings if headings else [primary_heading],
            primary_heading=primary_heading,
            is_scanned=True,
            ocr_applied=ocr_applied,
            is_empty=not bool(extracted.strip()),
            warning=page_warning,
        )
        return ParsedDocument(
            file_name=resolved_name,
            subject=subject,
            page_count=1,
            pages=[page],
            scanned_pages=[1],
            ocr_pages=[1] if ocr_applied else [],
            warnings=warnings,
        )

    def _run_gemini_vision(
        self,
        img_bytes: bytes,
        mime_type: str,
    ) -> tuple[str, Optional[str]]:
        if not _is_configured_key(self.gemini_api_key):
            return "", "Gemini API key not configured."
        b64_data = base64.b64encode(img_bytes).decode("ascii")
        prompt = (
            "Extract ALL text, headings, tables, formulas (using LaTeX), and labeled diagram details "
            "from this study image as clean structured Markdown. Do not invent content."
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.gemini_api_key.strip(),
        }
        last_err = "Gemini Vision request failed."
        with httpx.Client(timeout=self.vision_timeout_s) as client:
            for model in self.vision_models:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent"
                )
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code >= 400:
                        last_err = sanitize_error_message(
                            f"Gemini Vision HTTP {resp.status_code}",
                            secrets=(self.gemini_api_key,),
                        )
                        continue
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if candidates:
                        parts = (candidates[0].get("content") or {}).get("parts") or []
                        text = "\n".join(
                            str(p.get("text", "")) for p in parts if isinstance(p, dict)
                        ).strip()
                        if text:
                            return text, None
                except Exception as exc:
                    last_err = sanitize_error_message(
                        exc, secrets=(self.gemini_api_key,)
                    )
        return "", last_err

    @staticmethod
    def _extract_fast_text_pages(doc: fitz.Document) -> list[str]:
        """Fast page-by-page plain text extraction using PyMuPDF page.get_text('text')."""
        pages_text: list[str] = []
        for idx in range(len(doc)):
            raw = doc[idx].get_text("text") or ""
            lines = [line.strip() for line in raw.splitlines()]
            formatted: list[str] = []
            for line in lines:
                if not line:
                    if formatted and formatted[-1] != "":
                        formatted.append("")
                    continue
                formatted.append(line)
            pages_text.append("\n".join(formatted).strip())
        return pages_text

    def _extract_markdown_pages(self, doc: fitz.Document) -> list[str]:
        """Extract markdown page-by-page using PyMuPDF4LLM, preserving exact page alignment."""
        try:
            chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False)
            if isinstance(chunks, list) and len(chunks) == doc.page_count:
                return [
                    str(item.get("text", "") if isinstance(item, dict) else item)
                    for item in chunks
                ]
        except Exception as exc:
            logger.warning("pymupdf4llm page_chunks extraction failed, falling back per-page: %s", exc)

        pages_text: list[str] = []
        for idx in range(doc.page_count):
            try:
                page_md = pymupdf4llm.to_markdown(doc, pages=[idx], show_progress=False)
                pages_text.append(str(page_md or ""))
            except Exception as exc:
                logger.warning("pymupdf4llm failed on page %d, falling back to plain text: %s", idx + 1, exc)
                pages_text.append(doc[idx].get_text("text") or "")
        return pages_text

    @staticmethod
    def _extract_fast_blocks_pages(doc: fitz.Document) -> list[str]:
        """
        Fast page-by-page extraction using PyMuPDF `get_text("blocks")` for large PDFs
        (> 60 pages), formatting lightweight Markdown paragraphs & short headings.
        """
        pages_text: list[str] = []
        for idx in range(len(doc)):
            page = doc[idx]
            blocks = page.get_text("blocks") or []
            # Text blocks have block[6] == 0; sort top-to-bottom, left-to-right
            text_blocks = [
                b for b in blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
            ]
            text_blocks.sort(key=lambda b: (round(float(b[1]), 1), float(b[0])))

            formatted: list[str] = []
            for b in text_blocks:
                raw = " ".join(
                    line.strip() for line in str(b[4]).splitlines() if line.strip()
                )
                if not raw:
                    continue
                if len(raw) <= 80 and not raw.endswith((".", ",", ";", ":")):
                    formatted.append(f"## {raw}")
                else:
                    formatted.append(raw)
            pages_text.append("\n\n".join(formatted))
        return pages_text

    def _run_ocr(self, page: fitz.Page) -> tuple[str, bool, Optional[str]]:
        """Render a PDF page to an image and run available OCR fallback."""
        try:
            pix = page.get_pixmap(dpi=self.ocr_dpi)
            img_bytes = pix.tobytes("png")
        except Exception as exc:
            return "", False, f"Failed to render page for OCR: {exc}"
        return self._run_ocr_bytes(img_bytes, page_hint=page.number + 1)

    def _run_ocr_bytes(
        self, img_bytes: bytes, page_hint: int = 1
    ) -> tuple[str, bool, Optional[str]]:
        """Run custom OCR, RapidOCR, or pytesseract on raw image bytes."""
        if self._custom_ocr_fn is not None:
            try:
                text = self._custom_ocr_fn(img_bytes)
                return text, bool(text and text.strip()), None
            except Exception as exc:
                return "", False, f"Custom OCR failed: {exc}"

        # Try RapidOCR (pure-Python / ONNX Runtime)
        engine = self._get_rapidocr_engine()
        if engine is not None:
            try:
                result, _ = engine(img_bytes)
                if result:
                    lines = [item[1] for item in result if len(item) >= 2 and item[1]]
                    text = "\n".join(lines).strip()
                    return text, bool(text), None
                return "", True, None
            except Exception as exc:
                logger.warning("RapidOCR failed on page %d: %s", page_hint, exc)

        # Try pytesseract fallback if system Tesseract is installed
        try:
            import io
            import pytesseract
            from PIL import Image

            image = Image.open(io.BytesIO(img_bytes))
            text = pytesseract.image_to_string(image).strip()
            return text, bool(text), None
        except Exception as exc:
            return "", False, f"OCR unavailable or failed ({exc})."

    def _get_rapidocr_engine(self):
        if self._rapidocr_checked:
            return self._rapidocr_engine
        self._rapidocr_checked = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr_engine = RapidOCR()
        except Exception as exc:
            logger.info("RapidOCR not available: %s", exc)
            self._rapidocr_engine = None
        return self._rapidocr_engine

    @staticmethod
    def _extract_headings(markdown_text: str) -> list[str]:
        headings: list[str] = []
        for match in _HEADING_RE.finditer(markdown_text):
            cleaned = match.group(1).strip().strip("*_").strip()
            if cleaned:
                headings.append(cleaned)
        return headings


DocumentParser = PDFParser
