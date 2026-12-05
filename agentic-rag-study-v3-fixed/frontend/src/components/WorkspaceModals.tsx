"use client";

import React, { useEffect, useState } from "react";
import {
  Bookmark,
  FileText,
  FolderUp,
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
import { LibraryShelf } from "@/components/LibraryShelf";
import {
  ACCEPTED_UPLOAD_EXTENSIONS,
  fetchGalaxyChunks,
  searchTest,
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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4">
      <div className="flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl">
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
              lowPower3D={preferences.lowPower3D}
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
  lowPower3D,
  onUploadFiles,
  onDeleteDocument,
  onOpenPdf,
}: {
  documents: DocumentItem[];
  subjects: string[];
  activeSubject: string | null;
  lowPower3D?: boolean;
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

      {/* 3D Perspective Subject Library Shelf */}
      <div>
        <h3 className="text-xs font-medium uppercase tracking-wider text-[var(--text-muted)] mb-2.5">
          3D Subject Library Shelf ({documents.length})
        </h3>
        <LibraryShelf
          documents={documents}
          lowPower={lowPower3D}
          onOpenPdf={onOpenPdf}
          onDeleteDocument={onDeleteDocument}
        />
      </div>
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
            <option value="">All Documents</option>
            {documents.map((d) => (
              <option key={d.doc_id} value={d.doc_id}>
                {d.file_name}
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
        onSelectChunk={onOpenChunk}
      />

      <div className="space-y-3">
        {results.map((hit, idx) => (
          <div
            key={hit.child_id}
            className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 p-3.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2">
                <span className="rounded-full bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-muted)]">
                  #{idx + 1}
                </span>
                <button
                  type="button"
                  onClick={() => onOpenHit(hit)}
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2 py-0.5 text-xs font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                >
                  <FileText className="h-3 w-3 opacity-75" />
                  <span>
                    {hit.file_name} · p. {hit.page_number}
                  </span>
                </button>
                <span className="text-xs text-[var(--text-muted)]">
                  {hit.heading}
                </span>
              </div>

              <div className="font-mono-code flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
                <span>RRF: {hit.rrf_score.toFixed(4)}</span>
                {hit.dense_score !== null && (
                  <span>Dense: {hit.dense_score.toFixed(3)}</span>
                )}
                {hit.bm25_score !== null && (
                  <span>BM25: {hit.bm25_score.toFixed(2)}</span>
                )}
              </div>
            </div>

            <p className="text-xs leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
              {hit.child_text}
            </p>
          </div>
        ))}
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

function SettingsHealthView({
  health,
  onRefreshHealth,
}: {
  health: HealthResponse | null;
  onRefreshHealth: () => Promise<void>;
}) {
  const [refreshing, setRefreshing] = useState(false);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshHealth();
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
