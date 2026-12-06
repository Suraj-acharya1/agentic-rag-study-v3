"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  Maximize2,
  Minimize2,
  X,
} from "lucide-react";
import { fetchDocumentPages, fetchPdfBlobUrl } from "@/lib/api";
import type {
  ActivePdfTarget,
  DocumentItem,
  DocumentPageItem,
} from "@/types/rag";

interface PdfArtifactPanelProps {
  target: ActivePdfTarget | null;
  documents: DocumentItem[];
  activeSubject?: string | null;
  onSelectDocument: (target: ActivePdfTarget) => void;
  onClose: () => void;
}

const IMAGE_EXT_RE = /\.(png|jpe?g|webp)$/i;
const PDF_EXT_RE = /\.pdf$/i;

export function PdfArtifactPanel({
  target,
  documents,
  activeSubject,
  onSelectDocument,
  onClose,
}: PdfArtifactPanelProps) {
  const defaultDoc = useMemo(() => {
    if (documents.length === 0) return null;
    if (activeSubject) {
      const inSubject = documents.find((d) => d.subject === activeSubject);
      if (inSubject) return inSubject;
    }
    return documents[0];
  }, [documents, activeSubject]);

  const effectiveTarget: ActivePdfTarget | null = useMemo(() => {
    if (target) return target;
    if (!defaultDoc) return null;
    return {
      doc_id: defaultDoc.doc_id,
      file_name: defaultDoc.file_name,
      page_number: 1,
      subject: defaultDoc.subject,
    };
  }, [target, defaultDoc]);

  const activeDocRecord = useMemo(() => {
    if (!effectiveTarget) return null;
    return documents.find((d) => d.doc_id === effectiveTarget.doc_id) || null;
  }, [documents, effectiveTarget]);

  const [pageNumber, setPageNumber] = useState<number>(
    effectiveTarget?.page_number || 1
  );
  const [pageInput, setPageInput] = useState<string>(
    String(effectiveTarget?.page_number || 1)
  );
  const [extractedPages, setExtractedPages] = useState<DocumentPageItem[]>([]);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [blobLoading, setBlobLoading] = useState(false);
  const [blobError, setBlobError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"pdf" | "text">("pdf");
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Sync parent state when auto-selecting a doc on panel open or upload
  useEffect(() => {
    if (!target && defaultDoc) {
      onSelectDocument({
        doc_id: defaultDoc.doc_id,
        file_name: defaultDoc.file_name,
        page_number: 1,
        subject: defaultDoc.subject,
      });
    }
  }, [target, defaultDoc, onSelectDocument]);

  const targetDocId = effectiveTarget?.doc_id;
  const targetPage = effectiveTarget?.page_number;
  const targetFileName = effectiveTarget?.file_name || "";
  const isPdf = PDF_EXT_RE.test(targetFileName);
  const isImage = IMAGE_EXT_RE.test(targetFileName);

  useEffect(() => {
    if (targetDocId && targetPage) {
      setPageNumber(targetPage);
      setPageInput(String(targetPage));
    }
  }, [targetDocId, targetPage]);

  // Always load extracted pages so Text View works instantly for PDFs, PPTX, DOCX, and mobile fallback
  useEffect(() => {
    if (!targetDocId) {
      setExtractedPages([]);
      return;
    }
    let cancelled = false;
    fetchDocumentPages(targetDocId)
      .then((res) => {
        if (!cancelled) setExtractedPages(res.pages);
      })
      .catch(() => {
        if (!cancelled) setExtractedPages([]);
      });
    return () => {
      cancelled = true;
    };
  }, [targetDocId]);

  // Fetch raw PDF/image via authenticated Bearer token -> Blob URL (fixes cross-origin 401 blank iframe!)
  useEffect(() => {
    if (!targetDocId || (!isPdf && !isImage)) {
      setBlobUrl(null);
      setBlobError(null);
      setBlobLoading(false);
      return;
    }
    let cancelled = false;
    let createdUrl: string | null = null;
    setBlobLoading(true);
    setBlobError(null);
    setViewMode("pdf");
    fetchPdfBlobUrl(targetDocId)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        createdUrl = url;
        setBlobUrl(url);
        setBlobLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setBlobUrl(null);
        setBlobError(err instanceof Error ? err.message : "Could not load raw PDF file.");
        setBlobLoading(false);
        if (isPdf) setViewMode("text");
      });
    return () => {
      cancelled = true;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [targetDocId, isPdf, isImage]);

  const totalPages = activeDocRecord?.page_count || 0;

  const goToPage = (next: number) => {
    const clamped = Math.max(
      1,
      totalPages > 0 ? Math.min(totalPages, next) : next
    );
    setPageNumber(clamped);
    setPageInput(String(clamped));
  };

  const handlePageSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = Number(pageInput);
    if (Number.isFinite(parsed) && parsed >= 1) {
      goToPage(Math.floor(parsed));
    } else {
      setPageInput(String(pageNumber));
    }
  };

  const fileUrl = blobUrl;
  const iframeSrc = blobUrl && isPdf ? `${blobUrl}#page=${pageNumber}` : blobUrl;
  const touchStartY = useRef<number | null>(null);
  const currentExtractedPage =
    extractedPages.find((p) => p.page_number === pageNumber) ||
    extractedPages[0] ||
    null;

  return (
    <>
      <div
        onClick={() => (isFullscreen ? setIsFullscreen(false) : onClose())}
        aria-hidden="true"
        className={`no-print fixed inset-0 z-40 bg-black/70 backdrop-blur-[2px] ${
          isFullscreen ? "" : "md:hidden"
        }`}
      />
      <aside
        className={`no-print flex flex-col bg-[var(--bg-sidebar)] shadow-2xl transition-all ${
          isFullscreen
            ? "fixed inset-2 sm:inset-4 z-50 rounded-2xl border border-[var(--border-subtle)]"
            : "fixed inset-x-0 bottom-0 top-10 z-50 rounded-t-3xl border-t border-[var(--border-subtle)] md:static md:inset-auto md:z-auto md:h-full md:w-[54%] md:min-w-[440px] md:max-w-[880px] md:shrink-0 md:rounded-none md:border-t-0 md:border-l md:shadow-none"
        }`}
      >
        {/* Mobile bottom-sheet swipe handle */}
        <div
          onTouchStart={(e) => {
            touchStartY.current = e.touches[0]?.clientY ?? null;
          }}
          onTouchEnd={(e) => {
            if (touchStartY.current === null) return;
            const endY = e.changedTouches[0]?.clientY ?? touchStartY.current;
            if (endY - touchStartY.current > 70) {
              onClose();
            }
            touchStartY.current = null;
          }}
          className="flex justify-center pt-2 pb-1 md:hidden"
        >
          <span className="h-1 w-10 rounded-full bg-[var(--border-pill)]" />
        </div>
      {/* Header with Document Switcher */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-4 w-4 shrink-0 text-[var(--accent-coral)]" />
          {documents.length > 0 ? (
            <select
              value={effectiveTarget?.doc_id || ""}
              onChange={(e) => {
                const chosen = documents.find((d) => d.doc_id === e.target.value);
                if (chosen) {
                  onSelectDocument({
                    doc_id: chosen.doc_id,
                    file_name: chosen.file_name,
                    page_number: 1,
                    subject: chosen.subject,
                  });
                }
              }}
              className="max-w-[260px] truncate rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 text-xs font-medium text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
            >
              {documents.map((doc) => (
                <option key={doc.doc_id} value={doc.doc_id}>
                  {doc.file_name} ({doc.subject})
                </option>
              ))}
            </select>
          ) : (
            <span className="truncate text-xs font-medium text-[var(--text-primary)]">
              {effectiveTarget?.file_name || "Document Viewer"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setIsFullscreen((prev) => !prev)}
            title={isFullscreen ? "Exit full-screen PDF reader" : "Expand PDF reader to full screen"}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
          >
            {isFullscreen ? (
              <>
                <Minimize2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Split View</span>
              </>
            ) : (
              <>
                <Maximize2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Full Screen</span>
              </>
            )}
          </button>
          {iframeSrc && (
            <a
              href={iframeSrc}
              target="_blank"
              rel="noreferrer"
              title="Open file in new tab"
              className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors"
            >
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          )}
          {isPdf && effectiveTarget && (
            <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setViewMode("pdf")}
                className={`rounded-md px-2 py-0.5 cursor-pointer transition-colors ${
                  viewMode === "pdf"
                    ? "bg-[var(--accent-blue)] text-white"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                PDF
              </button>
              <button
                type="button"
                onClick={() => setViewMode("text")}
                className={`rounded-md px-2 py-0.5 cursor-pointer transition-colors ${
                  viewMode === "text"
                    ? "bg-[var(--accent-blue)] text-white"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                Text
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close document viewer"
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Page Navigation Bar */}
      {effectiveTarget && (
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 px-3.5 py-2 text-xs">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={pageNumber <= 1}
              onClick={() => goToPage(pageNumber - 1)}
              className="rounded-lg border border-[var(--border-subtle)] p-1 text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-35 cursor-pointer"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <form onSubmit={handlePageSubmit} className="flex items-center gap-1">
              <input
                type="text"
                value={pageInput}
                onChange={(e) => setPageInput(e.target.value)}
                onBlur={handlePageSubmit}
                className="w-11 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 text-center text-xs text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
              />
              <span className="text-[var(--text-muted)]">
                / {totalPages || "—"}
              </span>
            </form>
            <button
              type="button"
              disabled={totalPages > 0 && pageNumber >= totalPages}
              onClick={() => goToPage(pageNumber + 1)}
              className="rounded-lg border border-[var(--border-subtle)] p-1 text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-35 cursor-pointer"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {effectiveTarget.subject && (
            <span className="rounded-full bg-[var(--accent-blue)]/15 px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent-blue)]">
              {effectiveTarget.subject}
            </span>
          )}
        </div>
      )}

      {/* Optional snippet banner */}
      {effectiveTarget?.highlight_snippet && (
        <div className="border-b border-[var(--border-subtle)] bg-[var(--accent-coral)]/10 px-3.5 py-2 text-[11px] leading-relaxed text-[var(--text-muted)]">
          <span className="font-medium text-[var(--accent-coral)]">
            Cited excerpt:{" "}
          </span>
          <span className="line-clamp-2">{effectiveTarget.highlight_snippet}</span>
        </div>
      )}

      {/* Document Content Viewer */}
      <div className="flex flex-1 flex-col overflow-hidden bg-[var(--bg-canvas)]">
        {!effectiveTarget ? (
          <div className="flex flex-1 flex-col items-center justify-center text-center px-6">
            <FileText className="h-10 w-10 text-[var(--text-muted)]/50 mb-3" />
            <p className="text-sm font-medium text-[var(--text-primary)]">
              No document uploaded yet
            </p>
            <p className="mt-1 text-xs text-[var(--text-muted)]">
              Drop files anywhere or upload via the + menu to inspect them here.
            </p>
          </div>
        ) : isPdf && viewMode === "pdf" ? (
          blobLoading ? (
            <div className="flex flex-1 flex-col items-center justify-center text-center px-6">
              <p className="text-xs text-[var(--text-muted)]">
                Loading authenticated PDF viewer…
              </p>
            </div>
          ) : iframeSrc ? (
            <iframe
              key={`${effectiveTarget.doc_id}-${pageNumber}`}
              src={iframeSrc}
              title={effectiveTarget.file_name}
              className="h-full w-full flex-1 border-0 bg-white"
            />
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center text-center px-6 space-y-2">
              <p className="text-xs text-amber-400">
                {blobError || "Raw PDF file unavailable on server disk."}
              </p>
              <button
                type="button"
                onClick={() => setViewMode("text")}
                className="rounded-lg bg-[var(--accent-blue)] px-3 py-1.5 text-xs font-medium text-white cursor-pointer"
              >
                Open Extracted Text View
              </button>
            </div>
          )
        ) : isImage && fileUrl ? (
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <div className="overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={fileUrl}
                alt={effectiveTarget.file_name}
                className="mx-auto max-h-[380px] w-auto rounded-xl object-contain"
              />
            </div>
            {currentExtractedPage && (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                <div className="mb-2 text-xs font-medium uppercase tracking-wider text-[var(--text-muted)]">
                  Extracted Text &amp; Notes
                </div>
                <pre className="whitespace-pre-wrap text-xs leading-relaxed text-[var(--text-primary)] font-sans">
                  {currentExtractedPage.content}
                </pre>
              </div>
            )}
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto p-5">
            {currentExtractedPage ? (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3">
                <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2">
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    {currentExtractedPage.heading || `Page ${pageNumber}`}
                  </span>
                  <span className="text-[11px] text-[var(--text-muted)]">
                    Page {currentExtractedPage.page_number}
                  </span>
                </div>
                <pre className="whitespace-pre-wrap text-[13px] leading-relaxed text-[var(--text-primary)] font-sans">
                  {currentExtractedPage.content}
                </pre>
              </div>
            ) : (
              <p className="text-xs text-[var(--text-muted)] text-center py-8">
                Loading extracted document text…
              </p>
            )}
          </div>
        )}
      </div>
      </aside>
    </>
  );
}
