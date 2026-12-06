"use client";

import React, { useEffect, useState } from "react";
import {
  Bookmark,
  ExternalLink,
  FileText,
  FolderOpen,
  FolderUp,
  KeyRound,
  Loader2,
  Moon,
  RefreshCw,
  Search,
  Sparkles,
  Sun,
  Trash2,
  X,
} from "lucide-react";
import { KnowledgeGalaxy } from "@/components/KnowledgeGalaxy";
import {
  ACCEPTED_UPLOAD_EXTENSIONS,
  clearByokKeys,
  fetchGalaxyChunks,
  fetchQuota,
  loadByokKeys,
  saveByokKeys,
  searchTest,
  type QuotaStatus,
} from "@/lib/api";
import type { WorkspaceModalKind } from "@/components/Sidebar";
import type {
  ActivePdfTarget,
  DocumentItem,
  GalaxyChunkPoint,
  HealthResponse,
  SavedCitation,
  SearchHit,
  UserPreferences,
} from "@/types/rag";

interface WorkspaceModalsProps {
  activeModal: WorkspaceModalKind;
  onClose: () => void;
  documents: DocumentItem[];
  subjects: string[];
  activeSubject: string | null;
  onUploadFiles: (files: FileList, subject: string) => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
  onOpenPdfTarget: (target: ActivePdfTarget) => void;
  savedCitations: SavedCitation[];
  onRemoveSavedCitation: (id: string) => void;
  preferences: UserPreferences;
  onUpdatePreferences: (patch: Partial<UserPreferences>) => void;
  health: HealthResponse | null;
  onRefreshHealth: () => Promise<void>;
}

export function WorkspaceModals({
  activeModal,
  onClose,
  documents,
  subjects,
  activeSubject,
  onUploadFiles,
  onDeleteDocument,
  onOpenPdfTarget,
  savedCitations,
  onRemoveSavedCitation,
  preferences,
  onUpdatePreferences,
  health,
  onRefreshHealth,
}: WorkspaceModalsProps) {
  if (!activeModal) return null;

  return (
    <div className={`fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm ${activeModal === "inspector" ? "p-2 sm:p-4" : "p-4"}`}>
      <div
        className={`flex flex-col overflow-hidden rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl ${
          activeModal === "inspector"
            ? "h-[94vh] w-[96vw] max-w-[1600px]"
            : activeModal === "library"
              ? "max-h-[90vh] w-full max-w-4xl"
              : "max-h-[88vh] w-full max-w-3xl"
        }`}
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-3.5">
          <h2 className="font-serif-display text-xl font-normal text-[var(--text-primary)]">
            {activeModal === "library" && "Document Library"}
            {activeModal === "inspector" && "Hybrid Search Inspector"}
            {activeModal === "citations" && "Saved Citations"}
            {activeModal === "customize" && "Customize Workspace"}
            {activeModal === "settings" && "Settings & System Health"}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5">
          {activeModal === "library" && (
            <PdfLibraryView
              documents={documents}
              subjects={subjects}
              activeSubject={activeSubject}
              onUploadFiles={onUploadFiles}
              onDeleteDocument={onDeleteDocument}
              onOpenPdf={(doc) => {
                onOpenPdfTarget({
                  doc_id: doc.doc_id,
                  file_name: doc.file_name,
                  page_number: 1,
                  subject: doc.subject,
                });
                onClose();
              }}
            />
          )}

          {activeModal === "inspector" && (
            <SearchInspectorView
              subjects={subjects}
              documents={documents}
              lowPower3D={preferences.lowPower3D}
              onOpenHit={(hit) => {
                onOpenPdfTarget({
                  doc_id: hit.doc_id,
                  file_name: hit.file_name,
                  page_number: hit.page_number,
                  subject: hit.subject,
                  highlight_snippet: hit.child_text,
                });
                onClose();
              }}
              onOpenChunk={(chunk) => {
                onOpenPdfTarget({
                  doc_id: chunk.doc_id,
                  file_name: chunk.file_name,
                  page_number: chunk.page_number,
                  subject: chunk.subject,
                });
                onClose();
              }}
            />
          )}

          {activeModal === "citations" && (
            <SavedCitationsView
              citations={savedCitations}
              onRemove={onRemoveSavedCitation}
              onOpen={(cit) => {
                onOpenPdfTarget({
                  doc_id: cit.doc_id,
                  file_name: cit.file_name,
                  page_number: cit.page_number,
                  subject: cit.subject,
                  highlight_snippet: cit.snippet,
                });
                onClose();
              }}
            />
          )}

          {activeModal === "customize" && (
            <CustomizeView
              preferences={preferences}
              onUpdatePreferences={onUpdatePreferences}
            />
          )}

          {activeModal === "settings" && (
            <SettingsHealthView
              health={health}
              onRefreshHealth={onRefreshHealth}
            />
          )}
        </div>
      </div>
    </div>
  );
}

function PdfLibraryView({
  documents,
  subjects,
  activeSubject,
  onUploadFiles,
  onDeleteDocument,
  onOpenPdf,
}: {
  documents: DocumentItem[];
  subjects: string[];
  activeSubject: string | null;
  onUploadFiles: (files: FileList, subject: string) => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
  onOpenPdf: (doc: DocumentItem) => void;
}) {
  const [subject, setSubject] = useState(
    activeSubject || subjects[0] || "General"
  );
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [uploadCount, setUploadCount] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (activeSubject) {
      setSubject(activeSubject);
    }
  }, [activeSubject]);

  const [creatingNewSubject, setCreatingNewSubject] = useState(false);
  const [newSubjectDraft, setNewSubjectDraft] = useState("");
  const allSubjectOptions = Array.from(
    new Set(["General", ...subjects, ...(activeSubject ? [activeSubject] : [])])
  ).sort((a, b) => a.localeCompare(b));

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setError(null);
    setUploadCount(files.length);
    setBusy(true);
    try {
      const chosen = creatingNewSubject
        ? newSubjectDraft.trim() || "General"
        : subject.trim() || "General";
      await onUploadFiles(files, chosen);
      if (creatingNewSubject && newSubjectDraft.trim()) {
        setSubject(newSubjectDraft.trim());
        setCreatingNewSubject(false);
        setNewSubjectDraft("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
      setUploadCount(0);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-end">
        <div className="flex-1">
          <label className="block text-xs font-medium text-[var(--text-muted)] mb-1">
            Destination Subject Folder
          </label>
          {!creatingNewSubject ? (
            <select
              value={allSubjectOptions.includes(subject) ? subject : "General"}
              onChange={(e) => {
                if (e.target.value === "__NEW__") {
                  setCreatingNewSubject(true);
                  setNewSubjectDraft("");
                } else {
                  setSubject(e.target.value);
                }
              }}
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
            >
              {allSubjectOptions.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
              <option value="__NEW__">+ Create new subject…</option>
            </select>
          ) : (
            <div className="flex gap-2">
              <input
                type="text"
                value={newSubjectDraft}
                onChange={(e) => setNewSubjectDraft(e.target.value)}
                placeholder="Type new subject name (e.g. SEPM, TOC, Unix)"
                autoFocus
                className="flex-1 rounded-xl border border-[var(--accent-blue)] bg-[var(--bg-canvas)] px-3 py-2 text-sm text-[var(--text-primary)] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setCreatingNewSubject(false)}
                className="rounded-xl border border-[var(--border-subtle)] px-3 py-2 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Drag & drop upload zone */}
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void handleFiles(e.dataTransfer.files);
        }}
        className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-7 text-center transition-colors cursor-pointer ${
          dragging
            ? "border-[var(--accent-blue)] bg-[var(--accent-blue)]/10"
            : "border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 hover:border-[var(--accent-blue)]/60"
        }`}
      >
        <input
          type="file"
          accept={ACCEPTED_UPLOAD_EXTENSIONS}
          multiple
          className="hidden"
          onChange={(e) => void handleFiles(e.target.files)}
        />
        {busy ? (
          <Loader2 className="h-7 w-7 animate-spin text-[var(--accent-blue)] mb-2" />
        ) : (
          <FolderUp className="h-7 w-7 text-[var(--accent-blue)] mb-2" />
        )}
        <p className="text-sm font-medium text-[var(--text-primary)]">
          {busy
            ? `Queueing ${uploadCount > 1 ? `${uploadCount} files` : "file"}…`
            : "Drop PDF, PPTX, DOCX, TXT, MD, or Images here"}
        </p>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Background multi-format ingestion (up to 100 MB / 250 pages) with Qdrant + BM25 indexing
        </p>
      </label>

      {error && (
        <div
          className="rounded-xl border px-3.5 py-2.5 text-xs"
          style={{
            backgroundColor: "var(--badge-error-bg)",
            borderColor: "var(--badge-error-border)",
            color: "var(--badge-error-text)",
          }}
        >
          {error}
        </div>
      )}

      {/* Subject-Grouped Document List */}
      <SubjectGroupedLibrary
        documents={documents}
        onOpenPdf={onOpenPdf}
        onDeleteDocument={onDeleteDocument}
      />
    </div>
  );
}

function SearchInspectorView({
  subjects,
  documents,
  lowPower3D,
  onOpenHit,
  onOpenChunk,
}: {
  subjects: string[];
  documents: DocumentItem[];
  lowPower3D?: boolean;
  onOpenHit: (hit: SearchHit) => void;
  onOpenChunk: (chunk: GalaxyChunkPoint) => void;
}) {
  const [query, setQuery] = useState("");
  const [subject, setSubject] = useState("");
  const [docId, setDocId] = useState("");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<SearchHit[]>([]);
  const [galaxyChunks, setGalaxyChunks] = useState<GalaxyChunkPoint[]>([]);
  const [searched, setSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void fetchGalaxyChunks({
      subject: subject || null,
      doc_id: docId || null,
      limit: 400,
    })
      .then((res) => {
        if (active) setGalaxyChunks(res.chunks);
      })
      .catch(() => {
        if (active) setGalaxyChunks([]);
      });
    return () => {
      active = false;
    };
  }, [subject, docId, documents.length]);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await searchTest({
        query: query.trim(),
        subject: subject || null,
        doc_id: docId || null,
        top_k: 8,
      });
      setResults(res.results);
      setSearched(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <form onSubmit={handleRun} className="space-y-3">
        <div className="flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Test hybrid Qdrant + BM25 + RRF retrieval…"
            className="flex-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3.5 py-2 text-sm text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#3B82F6] px-4 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-40 cursor-pointer"
          >
            {loading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Search className="h-3.5 w-3.5" />
            )}
            <span>Search</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <select
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
            className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
          >
            <option value="">All Subjects</option>
            {subjects.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <select
            value={docId}
            onChange={(e) => setDocId(e.target.value)}
            className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
          >
            <option value="">All Documents ({documents.filter((d) => !subject || d.subject.toLowerCase() === subject.toLowerCase()).length})</option>
            {documents
              .filter((d) => !subject || d.subject.toLowerCase() === subject.toLowerCase())
              .map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.file_name} ({d.subject})
                </option>
              ))}
          </select>
        </div>
      </form>

      {error && (
        <div
          className="rounded-xl border px-3.5 py-2.5 text-xs"
          style={{
            backgroundColor: "var(--badge-error-bg)",
            borderColor: "var(--badge-error-border)",
            color: "var(--badge-error-text)",
          }}
        >
          {error}
        </div>
      )}

      {searched && results.length === 0 && (
        <p className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40 p-5 text-center text-xs text-[var(--text-muted)]">
          No matching chunks found.
        </p>
      )}

      <KnowledgeGalaxy
        chunks={galaxyChunks}
        searchHits={results}
        query={query}
        lowPower={lowPower3D}
        expanded
        onSelectChunk={onOpenChunk}
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {results.map((hit, idx) => {
          const cleanText = hit.child_text
            .replace(/^\[[^\]]+\]\s*/g, "")
            .trim();
          const relevancePct = Math.min(
            99,
            Math.max(45, Math.round((hit.rrf_score / 0.033) * 100))
          );
          return (
            <div
              key={hit.child_id}
              className="flex flex-col justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 p-4 hover:border-[var(--accent-blue)]/50 transition-colors"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded-full bg-[var(--accent-blue)]/15 px-2 py-0.5 text-[11px] font-semibold text-[var(--accent-blue)]">
                      #{idx + 1}
                    </span>
                    <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-primary)]">
                      {hit.subject}
                    </span>
                    <span className="text-xs font-medium text-[var(--text-primary)] truncate max-w-[220px]">
                      {hit.file_name}
                    </span>
                    <span className="rounded-md bg-[var(--bg-surface)] px-1.5 py-0.5 text-[11px] text-[var(--text-muted)]">
                      p. {hit.page_number}
                    </span>
                  </div>
                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-400">
                    {relevancePct}% match
                  </span>
                </div>

                {hit.heading && hit.heading !== "General" && (
                  <p className="text-xs font-semibold text-[var(--text-primary)] mb-1">
                    {hit.heading}
                  </p>
                )}

                <p className="text-xs leading-relaxed text-[var(--text-muted)] line-clamp-5 whitespace-pre-line">
                  {cleanText}
                </p>
              </div>

              <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2">
                <div className="font-mono-code flex items-center gap-2 text-[10px] text-[var(--text-muted)]">
                  <span>RRF {hit.rrf_score.toFixed(4)}</span>
                  {hit.dense_score !== null && (
                    <span>· Dense {hit.dense_score.toFixed(2)}</span>
                  )}
                  {hit.bm25_score !== null && (
                    <span>· BM25 {hit.bm25_score.toFixed(1)}</span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => onOpenHit(hit)}
                  className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent-blue)]/15 px-2.5 py-1 text-xs font-medium text-[var(--accent-blue)] hover:bg-[var(--accent-blue)]/25 transition-colors cursor-pointer"
                >
                  <FileText className="h-3 w-3" />
                  <span>Open Page</span>
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SavedCitationsView({
  citations,
  onRemove,
  onOpen,
}: {
  citations: SavedCitation[];
  onRemove: (id: string) => void;
  onOpen: (cit: SavedCitation) => void;
}) {
  if (citations.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-10 text-center">
        <Bookmark className="h-8 w-8 text-[var(--text-muted)]/50 mb-2" />
        <p className="text-sm font-medium text-[var(--text-primary)]">
          No saved citations yet
        </p>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Bookmark any citation from the &ldquo;Sources Checked&rdquo; strip below an answer.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {citations.map((cit) => (
        <div
          key={cit.id}
          className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 p-3.5"
        >
          <div className="flex items-center justify-between gap-2 mb-2">
            <button
              type="button"
              onClick={() => onOpen(cit)}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2 py-0.5 text-xs font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
            >
              <FileText className="h-3 w-3 opacity-75" />
              <span>
                {cit.file_name} · p. {cit.page_number}
              </span>
            </button>
            <button
              type="button"
              onClick={() => onRemove(cit.id)}
              className="rounded-lg p-1 text-[var(--text-muted)] hover:text-rose-400 cursor-pointer"
              title="Remove citation"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
          {cit.query && (
            <p className="mb-1 text-[11px] text-[var(--text-muted)]">
              Query: {cit.query}
            </p>
          )}
          <p className="text-xs leading-relaxed text-[var(--text-primary)]">
            {cit.snippet}
          </p>
        </div>
      ))}
    </div>
  );
}

function CustomizeView({
  preferences,
  onUpdatePreferences,
}: {
  preferences: UserPreferences;
  onUpdatePreferences: (patch: Partial<UserPreferences>) => void;
}) {
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-3.5">
        <div>
          <p className="text-sm font-medium text-[var(--text-primary)]">Theme</p>
          <p className="text-xs text-[var(--text-muted)]">
            Switch between obsidian dark mode and clean light mode
          </p>
        </div>
        <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => onUpdatePreferences({ theme: "dark" })}
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 cursor-pointer ${
              preferences.theme === "dark"
                ? "bg-[var(--accent-blue)] text-white"
                : "text-[var(--text-muted)]"
            }`}
          >
            <Moon className="h-3.5 w-3.5" />
            <span>Dark</span>
          </button>
          <button
            type="button"
            onClick={() => onUpdatePreferences({ theme: "light" })}
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 cursor-pointer ${
              preferences.theme === "light"
                ? "bg-[var(--accent-blue)] text-white"
                : "text-[var(--text-muted)]"
            }`}
          >
            <Sun className="h-3.5 w-3.5" />
            <span>Light</span>
          </button>
        </div>
      </div>

      <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-3.5">
        <div>
          <p className="text-sm font-medium text-[var(--text-primary)] flex items-center gap-1.5">
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
            <span>Reduced 3D Effects (Low-Power Mode)</span>
          </p>
          <p className="text-xs text-[var(--text-muted)]">
            Disable heavy 3D animations on battery or lower-power devices
          </p>
        </div>
        <button
          type="button"
          onClick={() =>
            onUpdatePreferences({ lowPower3D: !preferences.lowPower3D })
          }
          className={`rounded-full border px-3 py-1 text-xs font-medium cursor-pointer transition-colors ${
            preferences.lowPower3D
              ? "border-[var(--accent-blue)] bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]"
              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-muted)]"
          }`}
        >
          {preferences.lowPower3D ? "Low-Power On" : "Full 3D (60fps)"}
        </button>
      </div>

      <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-3.5">
        <div>
          <p className="text-sm font-medium text-[var(--text-primary)]">
            Strict Grounding
          </p>
          <p className="text-xs text-[var(--text-muted)]">
            Only answer from your uploaded study PDFs without external knowledge
          </p>
        </div>
        <button
          type="button"
          onClick={() =>
            onUpdatePreferences({
              strictGrounding: !preferences.strictGrounding,
            })
          }
          className={`rounded-full border px-3 py-1 text-xs font-medium cursor-pointer transition-colors ${
            preferences.strictGrounding
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-muted)]"
          }`}
        >
          {preferences.strictGrounding ? "Strict On" : "Flexible"}
        </button>
      </div>

      <div className="flex items-center justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-3.5">
        <div>
          <p className="text-sm font-medium text-[var(--text-primary)]">
            Show Agent Reasoning Steps
          </p>
          <p className="text-xs text-[var(--text-muted)]">
            Display live CRAG retrieval, grading, and citation steps in chat
          </p>
        </div>
        <button
          type="button"
          onClick={() =>
            onUpdatePreferences({ showReasoning: !preferences.showReasoning })
          }
          className={`rounded-full border px-3 py-1 text-xs font-medium cursor-pointer transition-colors ${
            preferences.showReasoning
              ? "border-[var(--accent-blue)] bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]"
              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-muted)]"
          }`}
        >
          {preferences.showReasoning ? "Visible" : "Hidden"}
        </button>
      </div>
    </div>
  );
}

function SubjectGroupedLibrary({
  documents,
  onOpenPdf,
  onDeleteDocument,
}: {
  documents: DocumentItem[];
  onOpenPdf: (doc: DocumentItem) => void;
  onDeleteDocument: (docId: string) => Promise<void>;
}) {
  const [filterSubject, setFilterSubject] = useState<string>("ALL");
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const grouped = React.useMemo(() => {
    const map = new Map<string, DocumentItem[]>();
    for (const d of documents) {
      const subj = (d.subject || "General").trim() || "General";
      const list = map.get(subj) || [];
      list.push(d);
      map.set(subj, list);
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [documents]);

  const visibleGroups =
    filterSubject === "ALL"
      ? grouped
      : grouped.filter(([subj]) => subj === filterSubject);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wider text-[var(--text-muted)]">
          Uploaded Study Materials ({documents.length})
        </h3>
        {grouped.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFilterSubject("ALL")}
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors cursor-pointer ${
                filterSubject === "ALL"
                  ? "bg-[var(--accent-blue)] text-white"
                  : "border border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              All ({documents.length})
            </button>
            {grouped.map(([subj, docs]) => (
              <button
                key={subj}
                type="button"
                onClick={() => setFilterSubject(subj)}
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors cursor-pointer ${
                  filterSubject === subj
                    ? "bg-[var(--accent-blue)] text-white"
                    : "border border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                {subj} ({docs.length})
              </button>
            ))}
          </div>
        )}
      </div>

      {documents.length === 0 ? (
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40 py-8 text-center text-xs text-[var(--text-muted)]">
          No documents uploaded yet. Pick a Destination Subject Folder above and drop your PDFs.
        </div>
      ) : (
        <div className="space-y-3">
          {visibleGroups.map(([subj, docs]) => (
            <div
              key={subj}
              className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 overflow-hidden"
            >
              <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/70 px-3.5 py-2">
                <div className="flex items-center gap-2">
                  <FolderOpen className="h-4 w-4 text-[var(--accent-blue)]" />
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    {subj}
                  </span>
                </div>
                <span className="rounded-full bg-[var(--bg-canvas)] px-2 py-0.5 text-[11px] text-[var(--text-muted)]">
                  {docs.length} file{docs.length === 1 ? "" : "s"}
                </span>
              </div>
              <div className="divide-y divide-[var(--border-subtle)]">
                {docs.map((doc) => (
                  <div
                    key={doc.doc_id}
                    className="flex items-center justify-between gap-3 px-3.5 py-2.5 hover:bg-[var(--bg-surface-hover)]/40 transition-colors"
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <FileText className="h-4 w-4 shrink-0 text-[var(--accent-coral)]" />
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-[var(--text-primary)]">
                          {doc.file_name}
                        </p>
                        <p className="text-[11px] text-[var(--text-muted)]">
                          {doc.page_count} page{doc.page_count === 1 ? "" : "s"} ·{" "}
                          {doc.indexed_vectors ? "Hybrid Ready" : "BM25 Ready"}
                        </p>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenPdf(doc)}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent-blue)] hover:text-[var(--accent-blue)] transition-colors cursor-pointer"
                      >
                        Open
                      </button>
                      <button
                        type="button"
                        disabled={deletingId === doc.doc_id}
                        onClick={async () => {
                          setDeletingId(doc.doc_id);
                          try {
                            await onDeleteDocument(doc.doc_id);
                          } finally {
                            setDeletingId(null);
                          }
                        }}
                        title="Delete document"
                        className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-rose-500/15 hover:text-rose-400 transition-colors cursor-pointer disabled:opacity-40"
                      >
                        {deletingId === doc.doc_id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function SettingsHealthView({
  health,
  onRefreshHealth,
}: {
  health: HealthResponse | null;
  onRefreshHealth: () => Promise<void>;
}) {
  const [refreshing, setRefreshing] = useState(false);
  const [groqKey, setGroqKey] = useState(() => loadByokKeys().groqKey);
  const [geminiKey, setGeminiKey] = useState(() => loadByokKeys().geminiKey);
  const [byokSavedMsg, setByokSavedMsg] = useState<string | null>(null);
  const [quota, setQuota] = useState<QuotaStatus | null>(null);

  const loadQuotaStatus = React.useCallback(async () => {
    try {
      const q = await fetchQuota();
      setQuota(q);
    } catch {
      setQuota(null);
    }
  }, []);

  useEffect(() => {
    void loadQuotaStatus();
  }, [loadQuotaStatus]);

  const handleSaveByok = async (e: React.FormEvent) => {
    e.preventDefault();
    saveByokKeys({ groqKey, geminiKey });
    setByokSavedMsg(
      groqKey.trim() || geminiKey.trim()
        ? "Saved in your browser! Your requests now run on your own API key (Unlimited)."
        : "Cleared custom keys. Using shared free quota (20/day)."
    );
    await loadQuotaStatus();
  };

  const handleClearByok = async () => {
    clearByokKeys();
    setGroqKey("");
    setGeminiKey("");
    setByokSavedMsg("Cleared custom keys. Using shared free quota (20/day).");
    await loadQuotaStatus();
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await Promise.allSettled([onRefreshHealth(), loadQuotaStatus()]);
    } finally {
      setRefreshing(false);
    }
  };

  const isCloud = Boolean(health?.providers.is_cloud_deployment);
  const ollamaLocalOnly = Boolean(health?.providers.ollama_local_only);
  const dbMode =
    health?.providers.database_mode === "supabase_postgres"
      ? "Supabase Postgres"
      : "Local SQLite";
  const storageMode = health?.providers.supabase_storage_configured
    ? "Supabase Storage"
    : "Local Ephemeral Disk";

  return (
    <div className="space-y-4">
      {/* BYOK (Bring Your Own API Key) + Daily Free Quota */}
      <form
        onSubmit={handleSaveByok}
        className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 p-4 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="text-sm font-medium text-[var(--text-primary)] flex items-center gap-1.5">
              <KeyRound className="h-4 w-4 text-[var(--accent-blue)]" />
              <span>Bring Your Own API Key (BYOK — Zero-Cost Unlimited)</span>
            </p>
            <p className="text-xs text-[var(--text-muted)]">
              Keys stay only in your browser and are sent securely per request — never stored in the server database.
            </p>
          </div>
          {quota && (
            <span
              className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                quota.using_byok
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              {quota.using_byok
                ? "Using Your Key · Unlimited"
                : `Free Quota: ${quota.used_today} / ${quota.daily_limit} today`}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[11px] font-medium text-[var(--text-muted)]">
                Groq API Key (Free)
              </label>
              <a
                href="https://console.groq.com/keys"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-0.5 text-[11px] text-[var(--accent-blue)] hover:underline"
              >
                <span>Get free key</span>
                <ExternalLink className="h-2.5 w-2.5" />
              </a>
            </div>
            <input
              type="password"
              value={groqKey}
              onChange={(e) => setGroqKey(e.target.value)}
              placeholder="gsk_..."
              autoComplete="off"
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
            />
          </div>

          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[11px] font-medium text-[var(--text-muted)]">
                Gemini API Key (Free)
              </label>
              <a
                href="https://aistudio.google.com/apikey"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-0.5 text-[11px] text-[var(--accent-blue)] hover:underline"
              >
                <span>Get free key</span>
                <ExternalLink className="h-2.5 w-2.5" />
              </a>
            </div>
            <input
              type="password"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder="AIza..."
              autoComplete="off"
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div className="flex items-center gap-2">
            <button
              type="submit"
              className="rounded-xl bg-[var(--accent-blue)] px-3.5 py-1.5 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
            >
              Save Keys
            </button>
            {(groqKey || geminiKey) && (
              <button
                type="button"
                onClick={handleClearByok}
                className="rounded-xl border border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                Clear Keys
              </button>
            )}
          </div>
          {byokSavedMsg && (
            <span className="text-[11px] text-emerald-400">{byokSavedMsg}</span>
          )}
        </div>
      </form>

      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-sm font-medium text-[var(--text-primary)]">
              Backend, Database &amp; Provider Health
            </p>
            <p className="text-xs text-[var(--text-muted)]">
              Live diagnostics from GET /health
            </p>
          </div>
          <button
            type="button"
            onClick={handleRefresh}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] cursor-pointer"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`}
            />
            <span>Refresh</span>
          </button>
        </div>

        {!health ? (
          <p className="text-xs text-rose-400">
            Could not reach FastAPI backend. Ensure your backend server is online.
          </p>
        ) : (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs">
              <StatusTile label="Status" value={health.status.toUpperCase()} ok />
              <StatusTile
                label="Database"
                value={dbMode}
                ok={health.providers.database_mode === "supabase_postgres"}
              />
              <StatusTile
                label="PDF Storage"
                value={storageMode}
                ok={Boolean(health.providers.supabase_storage_configured)}
              />
              <StatusTile
                label="Documents"
                value={String(health.documents_count)}
                ok
              />
              <StatusTile
                label="Child Chunks"
                value={String(health.child_chunks_count)}
                ok
              />
              <StatusTile
                label="Qdrant Index"
                value={health.qdrant_ready ? "Ready" : "Empty"}
                ok={health.qdrant_ready}
              />
              <StatusTile
                label="Groq API"
                value={health.providers.groq_configured ? "Configured" : "Not set"}
                ok={health.providers.groq_configured}
              />
              <StatusTile
                label="Gemini API"
                value={health.providers.gemini_configured ? "Configured" : "Not set"}
                ok={health.providers.gemini_configured}
              />
              <StatusTile
                label="Ollama"
                value={
                  isCloud && ollamaLocalOnly
                    ? "Local Mode Only"
                    : health.providers.ollama_host
                }
                ok={!isCloud}
              />
            </div>
            {isCloud && ollamaLocalOnly && (
              <p className="rounded-xl border border-amber-500/25 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200/90">
                Note: Ollama ({health.providers.ollama_host}) runs only on your local
                laptop. Cloud deployments use Groq &amp; Gemini automatically.
              </p>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function StatusTile({
  label,
  value,
  ok,
}: {
  label: string;
  value: string;
  ok: boolean;
}) {
  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2">
      <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
        {label}
      </div>
      <div className="mt-0.5 flex items-center gap-1.5 truncate font-medium text-[var(--text-primary)]">
        <span
          className={`h-1.5 w-1.5 shrink-0 rounded-full ${
            ok ? "bg-emerald-400" : "bg-amber-400"
          }`}
        />
        <span className="truncate">{value}</span>
      </div>
    </div>
  );
}
