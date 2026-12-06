"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  BookmarkCheck,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileDown,
  FileText,
  FolderOpen,
  Layers,
  Link2,
  Menu,
  PanelLeftOpen,
  Printer,
  Share2,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { AgentPipelineGraph } from "@/components/AgentPipelineGraph";
import { Composer } from "@/components/Composer";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { OrbAssistant } from "@/components/OrbAssistant";
import type {
  ChatMessage,
  CitationItem,
  DocumentItem,
  SavedCitation,
  ToastNotification,
  TraceStep,
  UploadJobStatus,
  UserPreferences,
} from "@/types/rag";

interface ChatWorkspaceProps {
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  onOpenMobileDrawer: () => void;
  messages: ChatMessage[];
  input: string;
  onInputChange: (next: string) => void;
  onSend: () => void;
  onStop: () => void;
  isStreaming: boolean;
  subjects: string[];
  activeSubject: string | null;
  onSelectSubject: (subject: string | null) => void;
  documents: DocumentItem[];
  preferences: UserPreferences;
  onUpdatePreferences: (patch: Partial<UserPreferences>) => void;
  isPdfPanelOpen: boolean;
  onTogglePdfPanel: () => void;
  onQuickUploadFiles: (files: FileList, subject: string) => Promise<void>;
  onSummarizeActiveDocs: () => void;
  onQuizActiveDocs: () => void;
  onExportPdf: () => void;
  onExportMarkdown: () => void;
  onExportAnki: () => void;
  onCreateShareLink: () => Promise<void>;
  uploadJobs: UploadJobStatus[];
  attachedDocs: DocumentItem[];
  onAttachLibraryDoc: (doc: DocumentItem) => void;
  onOpenAttachedDoc: (doc: DocumentItem) => void;
  onRemoveAttachedDoc: (docId: string) => void;
  onOpenLibrary: () => void;
  onOpenCitation: (citation: CitationItem) => void;
  onMakeFlashcards: (topic?: string, citations?: CitationItem[]) => void;
  savedCitations: SavedCitation[];
  onToggleBookmark: (citation: CitationItem, query?: string) => void;
  onFeedback: (
    message: ChatMessage,
    prevUserQuery: string | undefined,
    rating: 1 | -1
  ) => void;
  toast: ToastNotification | null;
}

const NODE_LABELS: Record<string, string> = {
  contextualize_query: "Follow-Up Context Resolver",
  subject_router: "Subject Router",
  full_doc_loader: "Fast Full-Document Loader",
  two_hop_retriever: "Two-Hop Cross-Document Retriever",
  query_decomposer: "Query Decomposer",
  hybrid_retriever: "Hybrid Retriever (Qdrant + BM25 + RRF)",
  reranker: "Cross-Encoder Reranker + Parent Hydration",
  crag_grader: "CRAG Relevance Grader",
  query_rewriter: "Query Rewriter (CRAG Retry)",
  grounded_synthesizer: "Grounded Synthesizer",
};

const LIVE_STEP_LABELS: Record<string, string> = {
  contextualize_query: "Resolving follow-up context...",
  subject_router: "Scoping subject folders...",
  full_doc_loader: "Reviewing your PDFs...",
  two_hop_retriever: "Tracing connected topics across PDFs...",
  query_decomposer: "Breaking down study questions...",
  hybrid_retriever: "Retrieving relevant pages...",
  reranker: "Ranking best passages...",
  crag_grader: "Verifying citations...",
  query_rewriter: "Refining search terms...",
  grounded_synthesizer: "Composing grounded answer...",
};

function getLiveThinkingLabel(traces?: TraceStep[]): string {
  if (!traces || traces.length === 0) {
    return "Reviewing your PDFs...";
  }
  const latest = traces[traces.length - 1];
  return LIVE_STEP_LABELS[latest.node] || "Verifying citations...";
}

function ThinkingDotPulse({ label }: { label: string }) {
  return (
    <div className="inline-flex items-center gap-2.5 text-sm text-[var(--text-muted)]">
      <span className="inline-flex items-center gap-1" aria-hidden="true">
        <span className="thinking-dot h-1.5 w-1.5 rounded-full bg-[var(--accent-blue)]" />
        <span className="thinking-dot thinking-dot-delay-1 h-1.5 w-1.5 rounded-full bg-[var(--accent-blue)]" />
        <span className="thinking-dot thinking-dot-delay-2 h-1.5 w-1.5 rounded-full bg-[var(--accent-blue)]" />
      </span>
      <span className="text-xs font-medium text-[var(--text-muted)]">
        {label}
      </span>
    </div>
  );
}

function formatTraceDetail(step: TraceStep): string {
  if (step.node === "contextualize_query") {
    return step.contextualized
      ? "Rewrote follow-up into self-contained query"
      : "Standalone query";
  }
  if (step.node === "subject_router") {
    return `Scope: ${step.target_subject || "all"}`;
  }
  if (step.node === "full_doc_loader") {
    return `Loaded all ${step.passages_count ?? 0} page(s) in 1 pass`;
  }
  if (step.node === "two_hop_retriever") {
    return `Cross-doc hop · ${step.passages_count ?? 0} passages`;
  }
  if (step.node === "query_decomposer") {
    return `${step.sub_queries?.length || 1} sub-query(s)`;
  }
  if (step.node === "hybrid_retriever") {
    return `${step.candidates_count ?? 0} fused candidates`;
  }
  if (step.node === "reranker") {
    return `Top ${step.passages_count ?? 0} parent passages`;
  }
  if (step.node === "crag_grader") {
    return step.is_relevant
      ? "Relevant evidence confirmed"
      : `Insufficient (${step.reason || "retrying"})`;
  }
  if (step.node === "query_rewriter") {
    return `Retry #${step.retry_count ?? 1}`;
  }
  if (step.node === "grounded_synthesizer") {
    return step.model
      ? `${step.model} · ${step.citations_count ?? 0} citations`
      : "Completed";
  }
  return "";
}

function ReasoningAccordion({
  traces,
  isStreaming,
  lowPower3D,
}: {
  traces: TraceStep[];
  isStreaming?: boolean;
  lowPower3D?: boolean;
}) {
  const [open, setOpen] = useState(Boolean(isStreaming));

  useEffect(() => {
    if (isStreaming) {
      setOpen(true);
    }
  }, [isStreaming]);

  return (
    <div className="mb-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/75 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-3.5 py-2 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
      >
        <span className="flex items-center gap-2 font-medium">
          {isStreaming ? (
            <OrbAssistant state="thinking" size={20} lowPower={lowPower3D} />
          ) : (
            <BrainCircuit className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
          )}
          <span>
            {isStreaming
              ? getLiveThinkingLabel(traces)
              : `Agent Reasoning (${traces.length} step${traces.length === 1 ? "" : "s"})`}
          </span>
        </span>
        {open ? (
          <ChevronDown className="h-3.5 w-3.5" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5" />
        )}
      </button>

      {open && (
        <div className="border-t border-[var(--border-subtle)] px-3.5 py-3 space-y-2.5">
          <AgentPipelineGraph traces={traces} isStreaming={isStreaming} />
          <div className="space-y-1.5">
            {traces.map((step, idx) => (
              <div
                key={`${step.node}-${idx}`}
                className="flex items-start justify-between gap-3 text-xs"
              >
                <span className="flex items-center gap-2 text-[var(--text-primary)]">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                  <span>{NODE_LABELS[step.node] || step.node}</span>
                </span>
                <span className="text-right text-[var(--text-muted)]">
                  {formatTraceDetail(step)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function SourcesCollapseBar({
  sources,
  model,
  retries,
  savedKeySet,
  prevUserMsg,
  onOpenCitation,
  onToggleBookmark,
}: {
  sources: CitationItem[];
  model?: string | null;
  retries?: number;
  savedKeySet: Set<string>;
  prevUserMsg?: string;
  onOpenCitation: (cit: CitationItem) => void;
  onToggleBookmark: (cit: CitationItem, query?: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);

  const uniqueDocCount = useMemo(
    () => new Set(sources.map((s) => s.doc_id)).size,
    [sources]
  );

  return (
    <div className="flex-1 min-w-0">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="inline-flex items-center gap-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
        >
          <span>
            Sources ({uniqueDocCount} file{uniqueDocCount === 1 ? "" : "s"} ·{" "}
            {sources.length} page{sources.length === 1 ? "" : "s"})
          </span>
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </button>

        {model && (
          <span className="font-mono-code text-[11px] lowercase text-[var(--text-muted)]">
            {model}
            {retries ? ` · ${retries} retry` : ""}
          </span>
        )}
      </div>

      {expanded && (
        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {sources.map((cit) => {
            const bookmarkKey = `${cit.doc_id}:${cit.page_number}:${cit.child_id}`;
            const isSaved = savedKeySet.has(bookmarkKey);
            return (
              <div
                key={`${cit.source_id}-${cit.doc_id}-${cit.page_number}`}
                className="inline-flex items-center overflow-hidden rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] text-xs text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] transition-colors"
              >
                <button
                  type="button"
                  onClick={() => onOpenCitation(cit)}
                  className="inline-flex items-center gap-1.5 px-2 py-0.5 hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                  title={cit.section_heading}
                >
                  <FileText className="h-3 w-3 shrink-0 opacity-75" />
                  <span className="font-medium">
                    {cit.file_name} · p. {cit.page_number}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => onToggleBookmark(cit, prevUserMsg)}
                  title={isSaved ? "Remove saved citation" : "Save citation"}
                  className="border-l border-[var(--border-pill)] px-1.5 py-0.5 hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                >
                  {isSaved ? (
                    <BookmarkCheck className="h-3 w-3 text-[var(--accent-blue)]" />
                  ) : (
                    <Bookmark className="h-3 w-3" />
                  )}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

const ROTATING_GREETINGS = [
  "What shall we think through?",
  "Which concept should we unpack today?",
  "Ready to master a new module?",
  "What are we studying today?",
  "Drop a PDF or ask a tough exam question.",
  "Let’s turn your notes into clarity.",
  "Which topic needs a deep dive?",
  "What would you like to revise next?",
  "Let’s break down something complex.",
  "Where should we start today?",
];

export function ChatWorkspace({
  sidebarCollapsed,
  onExpandSidebar,
  onOpenMobileDrawer,
  messages,
  input,
  onInputChange,
  onSend,
  onStop,
  isStreaming,
  subjects,
  activeSubject,
  onSelectSubject,
  documents,
  preferences,
  onUpdatePreferences,
  isPdfPanelOpen,
  onTogglePdfPanel,
  onQuickUploadFiles,
  onSummarizeActiveDocs,
  onQuizActiveDocs,
  onExportPdf,
  onExportMarkdown,
  onExportAnki,
  onCreateShareLink,
  uploadJobs,
  attachedDocs,
  onAttachLibraryDoc,
  onOpenAttachedDoc,
  onRemoveAttachedDoc,
  onOpenLibrary,
  onOpenCitation,
  onMakeFlashcards,
  savedCitations,
  onToggleBookmark,
  onFeedback,
  toast,
}: ChatWorkspaceProps) {
  const [greetingIndex, setGreetingIndex] = useState<number>(() =>
    Math.floor(Math.random() * ROTATING_GREETINGS.length)
  );
  useEffect(() => {
    if (messages.length === 0) {
      setGreetingIndex((prev) => {
        const next = Math.floor(Math.random() * ROTATING_GREETINGS.length);
        return next === prev ? (prev + 1) % ROTATING_GREETINGS.length : next;
      });
    }
  }, [messages.length, activeSubject]);
  const bottomRef = useRef<HTMLDivElement>(null);
  const shareMenuRef = useRef<HTMLDivElement>(null);
  const [shareOpen, setShareOpen] = useState(false);
  const [sharingLink, setSharingLink] = useState(false);

  const lastMessageContent = messages[messages.length - 1]?.content;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, lastMessageContent]);

  useEffect(() => {
    if (!shareOpen) return;
    const onOutside = (e: MouseEvent) => {
      if (
        shareMenuRef.current &&
        !shareMenuRef.current.contains(e.target as Node)
      ) {
        setShareOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, [shareOpen]);

  const savedKeySet = useMemo(() => {
    const set = new Set<string>();
    for (const item of savedCitations) {
      set.add(`${item.doc_id}:${item.page_number}:${item.child_id}`);
    }
    return set;
  }, [savedCitations]);

  const activeJobs = useMemo(
    () =>
      uploadJobs.filter(
        (j) =>
          j.status === "queued" ||
          j.status === "parsing" ||
          j.status === "chunking" ||
          j.status === "ready_bm25" ||
          j.status === "ready_for_chat" ||
          j.status === "indexing"
      ),
    [uploadJobs]
  );

  const isEmpty = messages.length === 0;
  const hasActiveDocs =
    attachedDocs.length > 0 ||
    (activeSubject
      ? documents.some((d) => d.subject === activeSubject)
      : documents.length > 0);

  return (
    <main className="relative flex min-w-0 flex-1 flex-col bg-[var(--bg-canvas)]">
      {/* Top Floating Bar */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-2 px-3 sm:px-4">
        <div className="flex items-center gap-1.5 sm:gap-2 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileDrawer}
            aria-label="Open menu"
            className="rounded-lg p-2 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] md:hidden cursor-pointer"
          >
            <Menu className="h-4 w-4" />
          </button>
          {sidebarCollapsed && (
            <button
              type="button"
              onClick={onExpandSidebar}
              title="Expand sidebar"
              className="hidden md:inline-flex rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}

          {/* Top-Left Share & Export PDF Button */}
          <div className="relative" ref={shareMenuRef}>
            <button
              type="button"
              disabled={messages.length === 0}
              onClick={() => setShareOpen((prev) => !prev)}
              title="Share & Export Conversation"
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--text-muted)] hover:border-[var(--accent-blue)]/50 hover:text-[var(--text-primary)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              <Share2 className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
              <span className="hidden sm:inline">Share &amp; Export</span>
              <ChevronDown className="h-3 w-3" />
            </button>

            {shareOpen && (
              <div
                className="absolute left-0 top-9 z-40 w-56 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5"
                style={{ boxShadow: "var(--shadow-popover)" }}
              >
                <button
                  type="button"
                  onClick={() => {
                    setShareOpen(false);
                    onExportPdf();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
                >
                  <Printer className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
                  <span>Export Printable PDF</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShareOpen(false);
                    onExportMarkdown();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
                >
                  <FileDown className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                  <span>Export Markdown (.md)</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShareOpen(false);
                    onExportAnki();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[var(--accent-coral)]" />
                  <span>Export Anki Deck (.tsv)</span>
                </button>
                <div className="my-1 border-t border-[var(--border-subtle)]" />
                <button
                  type="button"
                  disabled={sharingLink}
                  onClick={async () => {
                    setSharingLink(true);
                    try {
                      await onCreateShareLink();
                    } finally {
                      setSharingLink(false);
                      setShareOpen(false);
                    }
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <Link2 className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
                  <span>
                    {sharingLink
                      ? "Creating share link..."
                      : "Copy Read-Only Link"}
                  </span>
                </button>
              </div>
            )}
          </div>

          {activeSubject && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-0.5 text-xs text-[var(--text-muted)]">
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent-blue)]" />
              <span>Subject: {activeSubject}</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {activeJobs.length > 0 && (
            <span
              className="inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium"
              style={{
                backgroundColor: "var(--badge-info-bg)",
                borderColor: "var(--badge-info-border)",
                color: "var(--badge-info-text)",
              }}
            >
              <span className="inline-flex items-center gap-0.5" aria-hidden="true">
                <span className="thinking-dot h-1.5 w-1.5 rounded-full bg-current" />
                <span className="thinking-dot thinking-dot-delay-1 h-1.5 w-1.5 rounded-full bg-current" />
                <span className="thinking-dot thinking-dot-delay-2 h-1.5 w-1.5 rounded-full bg-current" />
              </span>
              <span className="max-w-[200px] truncate">
                {activeJobs.length === 1
                  ? `${activeJobs[0].file_name} · ${activeJobs[0].progress}%`
                  : `Indexing ${activeJobs.length} files…`}
              </span>
            </span>
          )}

          {toast && (
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium shadow-sm"
              style={
                toast.variant === "success"
                  ? {
                      backgroundColor: "var(--badge-success-bg)",
                      borderColor: "var(--badge-success-border)",
                      color: "var(--badge-success-text)",
                    }
                  : toast.variant === "error"
                    ? {
                        backgroundColor: "var(--badge-error-bg)",
                        borderColor: "var(--badge-error-border)",
                        color: "var(--badge-error-text)",
                      }
                    : {
                        backgroundColor: "var(--badge-info-bg)",
                        borderColor: "var(--badge-info-border)",
                        color: "var(--badge-info-text)",
                      }
              }
            >
              {toast.variant === "success" && (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              )}
              <span>{toast.message}</span>
            </span>
          )}

          <button
            type="button"
            onClick={onTogglePdfPanel}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors cursor-pointer ${
              isPdfPanelOpen
                ? "border-[var(--accent-blue)]/50 bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            <span>Doc Viewer</span>
          </button>
        </div>
      </header>

      {isEmpty ? (
        /* Empty State with subtle radial ambient glow behind composer */
        <div className="ambient-empty-glow flex flex-1 flex-col items-center justify-center px-4 pb-16">
          <div className="w-full max-w-[740px] text-center mb-7">
            <div className="mx-auto mb-3 flex items-center justify-center">
              <OrbAssistant
                state={isStreaming ? "streaming" : "idle"}
                size={72}
                lowPower={preferences.lowPower3D}
              />
            </div>
            <h1 className="font-serif-display text-3xl sm:text-4xl font-normal tracking-tight text-[var(--text-primary)]">
              {ROTATING_GREETINGS[greetingIndex]}
            </h1>
          </div>

          <Composer
            value={input}
            onChange={onInputChange}
            onSend={onSend}
            onStop={onStop}
            isStreaming={isStreaming}
            subjects={subjects}
            activeSubject={activeSubject}
            onSelectSubject={onSelectSubject}
            preferences={preferences}
            onUpdatePreferences={onUpdatePreferences}
            onQuickUploadFiles={onQuickUploadFiles}
            onSummarizeActiveDocs={onSummarizeActiveDocs}
            onQuizActiveDocs={onQuizActiveDocs}
            hasActiveDocs={hasActiveDocs}
            attachedDocs={attachedDocs}
            libraryDocs={documents}
            onAttachLibraryDoc={onAttachLibraryDoc}
            onOpenAttachedDoc={onOpenAttachedDoc}
            onRemoveAttachedDoc={onRemoveAttachedDoc}
            menuDirection="down"
          />

          {documents.length === 0 && (
            <button
              type="button"
              onClick={onOpenLibrary}
              className="mt-6 inline-flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 px-4 py-1.5 text-xs text-[var(--text-muted)] hover:border-[var(--accent-blue)]/50 hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <FolderOpen className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
              <span>
                Drop PDF, PPTX, DOCX, TXT, or Image files anywhere to start
              </span>
            </button>
          )}
        </div>
      ) : (
        /* Active Chat Thread */
        <>
          <div className="flex-1 overflow-y-auto px-4 pt-4 pb-8">
            <div className="mx-auto max-w-[68ch] space-y-7">
              {messages.map((msg, index) => {
                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[85%] rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4.5 py-3 text-[15.5px] leading-relaxed text-[var(--text-primary)]">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                // Deduplicate Sources Checked by (doc_id, page_number)
                const dedupedSources: CitationItem[] = [];
                const seenDocPage = new Set<string>();
                for (const cit of msg.citations || []) {
                  const key = `${cit.doc_id}:${cit.page_number}`;
                  if (!seenDocPage.has(key)) {
                    seenDocPage.add(key);
                    dedupedSources.push(cit);
                  }
                }

                const prevUserMsg =
                  index > 0 && messages[index - 1].role === "user"
                    ? messages[index - 1].content
                    : undefined;

                return (
                  <div key={msg.id} className="w-full">
                    {preferences.showReasoning &&
                      msg.traces &&
                      msg.traces.length > 0 && (
                        <ReasoningAccordion
                          traces={msg.traces}
                          isStreaming={msg.isStreaming}
                          lowPower3D={preferences.lowPower3D}
                        />
                      )}

                    {msg.error ? (
                      <div
                        className="rounded-2xl border px-4 py-3 text-sm"
                        style={{
                          backgroundColor: "var(--badge-error-bg)",
                          borderColor: "var(--badge-error-border)",
                          color: "var(--badge-error-text)",
                        }}
                      >
                        {msg.error}
                      </div>
                    ) : msg.content ? (
                      <MarkdownMessage
                        content={msg.content}
                        citations={msg.citations}
                        theme={preferences.theme}
                        onCitationClick={onOpenCitation}
                      />
                    ) : (
                      <div className="inline-flex items-center gap-2.5">
                        <OrbAssistant
                          state="thinking"
                          size={28}
                          lowPower={preferences.lowPower3D}
                        />
                        <ThinkingDotPulse
                          label={getLiveThinkingLabel(msg.traces)}
                        />
                      </div>
                    )}

                    {/* Collapsed-by-default Sources Toggle & Make Flashcards */}
                    {!msg.isStreaming && msg.content && (
                      <div className="mt-4 pt-2.5 border-t border-[var(--border-subtle)] space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          {dedupedSources.length > 0 ? (
                            <SourcesCollapseBar
                              sources={dedupedSources}
                              model={msg.model}
                              retries={msg.retries}
                              savedKeySet={savedKeySet}
                              prevUserMsg={prevUserMsg}
                              onOpenCitation={onOpenCitation}
                              onToggleBookmark={onToggleBookmark}
                            />
                          ) : (
                            <span className="font-mono-code text-[11px] lowercase text-[var(--text-muted)]">
                              {msg.model || ""}
                            </span>
                          )}
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => onFeedback(msg, prevUserMsg, 1)}
                              aria-label="Thumbs up"
                              title="Helpful grounded answer"
                              className={`rounded-full border p-1.5 transition-colors cursor-pointer ${
                                msg.rating === 1
                                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-500"
                                  : "border-[var(--border-pill)] bg-[var(--bg-pill)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                              }`}
                            >
                              <ThumbsUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onFeedback(msg, prevUserMsg, -1)}
                              aria-label="Thumbs down"
                              title="Needs improvement"
                              className={`rounded-full border p-1.5 transition-colors cursor-pointer ${
                                msg.rating === -1
                                  ? "border-rose-500/50 bg-rose-500/15 text-rose-500"
                                  : "border-[var(--border-pill)] bg-[var(--bg-pill)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                              }`}
                            >
                              <ThumbsDown className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                onMakeFlashcards(prevUserMsg, msg.citations)
                              }
                              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-1 text-xs font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                            >
                              <Layers className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
                              <span>Make Flashcards</span>
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          </div>

          <div className="shrink-0 px-4 pb-4 pt-2 bg-gradient-to-t from-[var(--bg-canvas)] via-[var(--bg-canvas)] to-transparent">
            <Composer
              value={input}
              onChange={onInputChange}
              onSend={onSend}
              onStop={onStop}
              isStreaming={isStreaming}
              subjects={subjects}
              activeSubject={activeSubject}
              onSelectSubject={onSelectSubject}
              preferences={preferences}
              onUpdatePreferences={onUpdatePreferences}
              onQuickUploadFiles={onQuickUploadFiles}
              onSummarizeActiveDocs={onSummarizeActiveDocs}
              onQuizActiveDocs={onQuizActiveDocs}
              hasActiveDocs={hasActiveDocs}
              attachedDocs={attachedDocs}
              libraryDocs={documents}
              onAttachLibraryDoc={onAttachLibraryDoc}
              onOpenAttachedDoc={onOpenAttachedDoc}
              onRemoveAttachedDoc={onRemoveAttachedDoc}
              menuDirection="up"
            />
          </div>
        </>
      )}
    </main>
  );
}
