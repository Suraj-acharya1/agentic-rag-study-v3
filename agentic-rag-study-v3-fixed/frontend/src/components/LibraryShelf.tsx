"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ExternalLink,
  FileImage,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Loader2,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useLowPower3D } from "@/lib/useLowPower3D";
import type { DocumentItem } from "@/types/rag";

interface LibraryShelfProps {
  documents: DocumentItem[];
  lowPower?: boolean;
  onOpenPdf: (doc: DocumentItem) => void;
  onDeleteDocument: (docId: string) => Promise<void>;
  onSummarizeSubject?: (subject: string) => void;
}

const SUBJECT_ACCENTS = [
  { border: "rgba(56, 189, 248, 0.45)", glow: "rgba(56, 189, 248, 0.16)", dot: "#38BDF8" },
  { border: "rgba(167, 139, 250, 0.45)", glow: "rgba(167, 139, 250, 0.16)", dot: "#A78BFA" },
  { border: "rgba(52, 211, 153, 0.45)", glow: "rgba(52, 211, 153, 0.16)", dot: "#34D399" },
  { border: "rgba(251, 146, 60, 0.45)", glow: "rgba(251, 146, 60, 0.16)", dot: "#FB923C" },
  { border: "rgba(244, 114, 182, 0.45)", glow: "rgba(244, 114, 182, 0.16)", dot: "#F472B6" },
];

function accentForSubject(subject: string) {
  let hash = 0;
  for (let i = 0; i < subject.length; i += 1) {
    hash = (hash * 31 + subject.charCodeAt(i)) | 0;
  }
  return SUBJECT_ACCENTS[Math.abs(hash) % SUBJECT_ACCENTS.length];
}

function formatBadge(fileName: string): { label: string; icon: "img" | "ppt" | "doc" } {
  const lower = fileName.toLowerCase();
  if (/\.(png|jpg|jpeg|webp)$/.test(lower)) return { label: "IMG", icon: "img" };
  if (/\.pptx$/.test(lower)) return { label: "PPTX", icon: "ppt" };
  if (/\.docx$/.test(lower)) return { label: "DOCX", icon: "doc" };
  if (/\.md$/.test(lower)) return { label: "MD", icon: "doc" };
  if (/\.txt$/.test(lower)) return { label: "TXT", icon: "doc" };
  return { label: "PDF", icon: "doc" };
}

function ShelfCard({
  doc,
  accent,
  lowPower,
  deleting,
  onOpen,
  onDelete,
}: {
  doc: DocumentItem;
  accent: { border: string; glow: string; dot: string };
  lowPower: boolean;
  deleting: boolean;
  onOpen: () => void;
  onDelete: () => Promise<void>;
}) {
  const [tilt, setTilt] = useState({ rx: 0, ry: 0, gx: 50, gy: 50 });
  const fmt = formatBadge(doc.file_name);

  return (
    <div
      style={{ perspective: "1000px" }}
      onPointerMove={(e) => {
        if (lowPower || e.pointerType === "touch") return;
        const rect = e.currentTarget.getBoundingClientRect();
        const px = (e.clientX - rect.left) / rect.width;
        const py = (e.clientY - rect.top) / rect.height;
        setTilt({
          rx: (0.5 - py) * 10,
          ry: (px - 0.5) * 12,
          gx: Math.round(px * 100),
          gy: Math.round(py * 100),
        });
      }}
      onPointerLeave={() => setTilt({ rx: 0, ry: 0, gx: 50, gy: 50 })}
    >
      <div
        className="relative flex flex-col justify-between rounded-2xl border bg-[var(--bg-surface)]/90 p-3.5 transition-transform duration-200 ease-out will-change-transform"
        style={{
          borderColor: accent.border,
          transform: lowPower
            ? undefined
            : `rotateX(${tilt.rx}deg) rotateY(${tilt.ry}deg) translateZ(4px)`,
          backgroundImage: lowPower
            ? undefined
            : `radial-gradient(circle at ${tilt.gx}% ${tilt.gy}%, ${accent.glow}, transparent 65%)`,
          boxShadow: "0 10px 26px rgba(0, 0, 0, 0.22)",
        }}
      >
        <div className="space-y-2">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              {fmt.icon === "img" ? (
                <FileImage className="h-4 w-4 shrink-0 text-sky-400" />
              ) : fmt.icon === "ppt" ? (
                <FileSpreadsheet className="h-4 w-4 shrink-0 text-amber-400" />
              ) : (
                <FileText className="h-4 w-4 shrink-0 text-[var(--accent-coral)]" />
              )}
              <span className="truncate text-sm font-medium text-[var(--text-primary)]">
                {doc.file_name}
              </span>
            </div>

            <span className="shrink-0 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono-code text-[10px] text-[var(--text-muted)]">
              {fmt.label}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
            <span>{doc.page_count} pages</span>
            {doc.scanned_pages.length > 0 && (
              <span className="inline-flex items-center gap-1 text-amber-500">
                <AlertTriangle className="h-3 w-3" />
                OCR: {doc.scanned_pages.length}p
              </span>
            )}
          </div>
        </div>

        <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={onOpen}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--accent-blue)]/50 cursor-pointer"
          >
            <ExternalLink className="h-3 w-3 text-[var(--accent-blue)]" />
            <span>Open</span>
          </button>

          <button
            type="button"
            disabled={deleting}
            onClick={() => void onDelete()}
            className="rounded-xl border border-[var(--border-subtle)] p-1.5 text-[var(--text-muted)] hover:border-rose-500/40 hover:text-rose-400 disabled:opacity-40 cursor-pointer"
            title="Delete document"
          >
            {deleting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>
    </div>
  );
}

/**
 * 3D Perspective PDF Library Shelf grouped by Subject color with smooth pointer-hover 3D tilt.
 */
export function LibraryShelf({
  documents,
  lowPower,
  onOpenPdf,
  onDeleteDocument,
  onSummarizeSubject,
}: LibraryShelfProps) {
  const autoLowPower = useLowPower3D(lowPower);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const grouped = useMemo(() => {
    const map = new Map<string, DocumentItem[]>();
    for (const doc of documents) {
      const subj = doc.subject || "General";
      const list = map.get(subj) || [];
      list.push(doc);
      map.set(subj, list);
    }
    return Array.from(map.entries()).sort(([a], [b]) => a.localeCompare(b));
  }, [documents]);

  if (documents.length === 0) {
    return (
      <p className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40 p-5 text-center text-xs text-[var(--text-muted)]">
        No documents uploaded yet.
      </p>
    );
  }

  return (
    <div className="space-y-5">
      {grouped.map(([subj, docs]) => {
        const accent = accentForSubject(subj);
        return (
          <section key={subj} className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: accent.dot }}
                />
                <FolderOpen className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                  {subj}
                </h4>
                <span className="text-[11px] text-[var(--text-muted)]">
                  ({docs.length})
                </span>
              </div>

              {onSummarizeSubject && (
                <button
                  type="button"
                  onClick={() => onSummarizeSubject(subj)}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-0.5 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  <Sparkles className="h-3 w-3 text-[var(--accent-blue)]" />
                  <span>Summarize</span>
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {docs.map((doc) => (
                <ShelfCard
                  key={doc.doc_id}
                  doc={doc}
                  accent={accent}
                  lowPower={autoLowPower}
                  deleting={deletingId === doc.doc_id}
                  onOpen={() => onOpenPdf(doc)}
                  onDelete={async () => {
                    setDeletingId(doc.doc_id);
                    try {
                      await onDeleteDocument(doc.doc_id);
                    } finally {
                      setDeletingId(null);
                    }
                  }}
                />
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}
