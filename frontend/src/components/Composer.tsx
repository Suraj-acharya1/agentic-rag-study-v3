"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Baby,
  BookOpenCheck,
  CheckCircle2,
  ChevronDown,
  FileText,
  FolderUp,
  GraduationCap,
  Layers,
  Loader2,
  Plus,
  Sparkles,
  Square,
  WifiOff,
  X,
} from "lucide-react";
import { ACCEPTED_UPLOAD_EXTENSIONS } from "@/lib/api";
import type {
  DocumentItem,
  ProviderPreference,
  StudyMode,
  UserPreferences,
} from "@/types/rag";

interface ComposerProps {
  value: string;
  onChange: (next: string) => void;
  onSend: () => void;
  onStop?: () => void;
  isStreaming: boolean;
  subjects: string[];
  activeSubject: string | null;
  onSelectSubject: (subject: string | null) => void;
  preferences: UserPreferences;
  onUpdatePreferences: (patch: Partial<UserPreferences>) => void;
  onQuickUploadFiles: (files: FileList, subject: string) => Promise<void>;
  onSummarizeActiveDocs: () => void;
  onQuizActiveDocs: () => void;
  hasActiveDocs: boolean;
  attachedDocs?: DocumentItem[];
  libraryDocs?: DocumentItem[];
  onAttachLibraryDoc?: (doc: DocumentItem) => void;
  onOpenAttachedDoc?: (doc: DocumentItem) => void;
  onRemoveAttachedDoc?: (docId: string) => void;
  menuDirection?: "up" | "down";
}

const MODEL_OPTIONS: Array<{
  value: ProviderPreference;
  label: string;
  shortLabel: string;
}> = [
  { value: "auto", label: "Auto · Groq", shortLabel: "Auto · Groq" },
  { value: "gemini", label: "Gemini Flash", shortLabel: "Gemini Flash" },
  { value: "ollama", label: "Offline · Ollama", shortLabel: "Offline · Ollama" },
];

export function Composer({
  value,
  onChange,
  onSend,
  onStop,
  isStreaming,
  subjects,
  activeSubject,
  onSelectSubject,
  preferences,
  onUpdatePreferences,
  onQuickUploadFiles,
  onSummarizeActiveDocs,
  onQuizActiveDocs,
  hasActiveDocs,
  attachedDocs = [],
  libraryDocs = [],
  onAttachLibraryDoc,
  onOpenAttachedDoc,
  onRemoveAttachedDoc,
  menuDirection = "up",
}: ComposerProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [libPickerOpen, setLibPickerOpen] = useState(false);
  const [uploadSubject, setUploadSubject] = useState(
    activeSubject && activeSubject.toLowerCase() !== "string"
      ? activeSubject
      : "General"
  );
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const menuContainerRef = useRef<HTMLDivElement>(null);
  const modelContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    setUploadSubject(
      activeSubject && activeSubject.toLowerCase() !== "string"
        ? activeSubject
        : "General"
    );
  }, [activeSubject]);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        menuContainerRef.current &&
        !menuContainerRef.current.contains(target)
      ) {
        setMenuOpen(false);
      }
      if (
        modelContainerRef.current &&
        !modelContainerRef.current.contains(target)
      ) {
        setModelOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const activeModelValue: ProviderPreference = preferences.offlineMode
    ? "ollama"
    : preferences.provider;

  const activeModelOption =
    MODEL_OPTIONS.find((opt) => opt.value === activeModelValue) ||
    MODEL_OPTIONS[0];

  const handleModelSelect = (next: ProviderPreference) => {
    if (next === "ollama") {
      onUpdatePreferences({ offlineMode: true, provider: "ollama" });
    } else {
      onUpdatePreferences({ offlineMode: false, provider: next });
    }
    setModelOpen(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && value.trim()) {
        onSend();
      }
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setUploadError(null);
    setIsUploading(true);
    try {
      const targetSubject =
        activeSubject && activeSubject.trim()
          ? activeSubject.trim()
          : uploadSubject.trim() && uploadSubject.trim().toLowerCase() !== "string"
            ? uploadSubject.trim()
            : "General";
      await onQuickUploadFiles(files, targetSubject);
      setMenuOpen(false);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Failed to queue file upload."
      );
    } finally {
      setIsUploading(false);
      e.target.value = "";
    }
  };

  return (
    <div className="w-full max-w-[740px] mx-auto">
      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPTED_UPLOAD_EXTENSIONS}
        multiple
        className="hidden"
        onChange={handleFileChange}
      />

      {/* Pill-shaped floating composer */}
      <div
        className="relative rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5 transition-colors focus-within:border-[var(--accent-blue)]/60"
        style={{ boxShadow: "var(--shadow-composer)" }}
      >
        {attachedDocs.length > 0 && (
          <div className="mb-2 flex flex-wrap items-center gap-1.5 px-1">
            {attachedDocs.map((doc) => (
              <div
                key={doc.doc_id}
                className="inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs"
                style={{
                  backgroundColor: "var(--badge-success-bg)",
                  borderColor: "var(--badge-success-border)",
                  color: "var(--badge-success-text)",
                }}
              >
                <button
                  type="button"
                  onClick={() => onOpenAttachedDoc?.(doc)}
                  className="inline-flex items-center gap-1.5 hover:opacity-85 cursor-pointer"
                  title={`Open ${doc.file_name} (${doc.subject})`}
                >
                  <CheckCircle2 className="h-3 w-3 shrink-0" />
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="font-medium max-w-[190px] truncate">
                    {doc.file_name}
                  </span>
                  <span className="opacity-80">· {doc.page_count}p</span>
                </button>
                <button
                  type="button"
                  onClick={() => onRemoveAttachedDoc?.(doc.doc_id)}
                  aria-label={`Remove ${doc.file_name}`}
                  className="ml-0.5 rounded-full p-0.5 hover:bg-black/10 dark:hover:bg-white/10 cursor-pointer"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            ))}
          </div>
        )}

        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          maxLength={4000}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            activeSubject
              ? `Ask about ${activeSubject} docs…`
              : "Ask anything across your uploaded study files…"
          }
          className="w-full resize-none bg-transparent px-2 pt-1 pb-2 text-[15.5px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
        />

        <div className="flex items-center justify-between gap-2 pt-1">
          {/* Left Animated + Popover trigger & Subject badge */}
          <div className="relative flex items-center gap-2" ref={menuContainerRef}>
            <button
              type="button"
              onClick={() => {
                setUploadError(null);
                setMenuOpen((prev) => !prev);
              }}
              aria-label="Open study actions menu"
              aria-expanded={menuOpen}
              className={`flex h-9 w-9 items-center justify-center rounded-full border transition-colors cursor-pointer ${
                menuOpen
                  ? "border-[var(--accent-blue)]/60 bg-[var(--bg-surface-hover)] text-[var(--text-primary)]"
                  : "border-[var(--border-subtle)] bg-transparent text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Plus
                className={`h-4 w-4 transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] ${
                  menuOpen ? "rotate-45" : "rotate-0"
                }`}
              />
            </button>

            {activeSubject && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--accent-blue)]/35 bg-[var(--accent-blue)]/10 px-2.5 py-1 text-xs font-medium text-[var(--accent-blue)]">
                <Layers className="h-3 w-3" />
                <span>{activeSubject}</span>
                <button
                  type="button"
                  onClick={() => onSelectSubject(null)}
                  className="hover:opacity-75 cursor-pointer"
                  aria-label="Clear subject filter"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            )}

            {/* Floating Rearranged RAG Controls Popover */}
            {menuOpen && (
              <div
                className={`absolute left-0 z-40 w-[min(320px,calc(100vw-24px))] rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2 ${
                  menuDirection === "down" ? "top-11" : "bottom-11"
                }`}
                style={{ boxShadow: "var(--shadow-popover)" }}
              >
                {/* 1. Upload Files (PDF/PPT/Word/Image) */}
                <div className="px-1.5 pt-1 pb-1.5 space-y-1.5">
                  <button
                    type="button"
                    disabled={isUploading}
                    onClick={() => fileInputRef.current?.click()}
                    className="flex w-full items-center justify-between rounded-xl border border-[var(--accent-blue)]/30 bg-[var(--accent-blue)]/10 px-3 py-2 text-left text-xs font-medium text-[var(--accent-blue)] hover:bg-[var(--accent-blue)]/18 transition-colors disabled:opacity-50 cursor-pointer"
                  >
                    <span className="flex items-center gap-2.5">
                      {isUploading ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <FolderUp className="h-4 w-4" />
                      )}
                      <span>Upload Files (PDF/PPT/Word/Image)</span>
                    </span>
                  </button>

                  {!activeSubject ? (
                    <div className="flex items-center gap-1.5 px-1">
                      <span className="text-[11px] text-[var(--text-muted)] shrink-0">
                        Folder:
                      </span>
                      <input
                        type="text"
                        value={uploadSubject}
                        onChange={(e) => setUploadSubject(e.target.value)}
                        placeholder="General"
                        className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-xs text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
                      />
                    </div>
                  ) : (
                    <div className="px-1 text-[11px] text-[var(--text-muted)]">
                      Uploads bind directly to{" "}
                      <span className="font-medium text-[var(--accent-blue)]">
                        {activeSubject}
                      </span>
                    </div>
                  )}

                  {uploadError && (
                    <p
                      className="px-1 text-[11px]"
                      style={{ color: "var(--badge-error-text)" }}
                    >
                      {uploadError}
                    </p>
                  )}
                </div>

                <div className="my-1 border-t border-[var(--border-subtle)]" />

                {/* 2. Summarize Active Docs & 3. Quiz / Mock Exam */}
                <div className="space-y-0.5">
                  <button
                    type="button"
                    disabled={!hasActiveDocs || isStreaming}
                    onClick={() => {
                      setMenuOpen(false);
                      onSummarizeActiveDocs();
                    }}
                    className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                  >
                    <Sparkles className="h-4 w-4 text-[var(--accent-blue)]" />
                    <span>Summarize Active Docs</span>
                  </button>

                  <button
                    type="button"
                    disabled={!hasActiveDocs || isStreaming}
                    onClick={() => {
                      setMenuOpen(false);
                      onQuizActiveDocs();
                    }}
                    className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                  >
                    <GraduationCap className="h-4 w-4 text-[var(--accent-coral)]" />
                    <span>Quiz / Mock Exam</span>
                  </button>
                </div>

                <div className="my-1.5 border-t border-[var(--border-subtle)]" />

                {/* 4. Subject Scope */}
                <div className="px-2 py-1">
                  <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                    Subject Scope
                  </label>
                  <select
                    value={activeSubject || ""}
                    onChange={(e) =>
                      onSelectSubject(e.target.value ? e.target.value : null)
                    }
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-blue)] focus:outline-none"
                  >
                    <option value="">All Subjects</option>
                    {subjects.map((subj) => (
                      <option key={subj} value={subj}>
                        {subj}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="my-1.5 border-t border-[var(--border-subtle)]" />

                {/* 5. Explain-Like-I'm-5 / Exam-Style Toggle */}
                <div className="px-2 py-1">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1.5">
                    Answer Style
                  </div>
                  <div className="grid grid-cols-3 gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-1">
                    {(
                      [
                        { id: "study", label: "Study", icon: Layers },
                        { id: "eli5", label: "ELI5", icon: Baby },
                        { id: "exam", label: "Exam", icon: BookOpenCheck },
                      ] as Array<{
                        id: StudyMode;
                        label: string;
                        icon: typeof Layers;
                      }>
                    ).map((item) => {
                      const Icon = item.icon;
                      const active = preferences.studyMode === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() =>
                            onUpdatePreferences({ studyMode: item.id })
                          }
                          className={`inline-flex items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
                            active
                              ? "bg-[var(--accent-blue)] text-white"
                              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          <Icon className="h-3 w-3" />
                          <span>{item.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 6. Offline Mode */}
                <div className="mt-1">
                  <ToggleMenuRow
                    icon={<WifiOff className="h-4 w-4" />}
                    label="Offline Mode (Ollama)"
                    checked={preferences.offlineMode}
                    onToggle={() =>
                      onUpdatePreferences({
                        offlineMode: !preferences.offlineMode,
                        provider: !preferences.offlineMode ? "ollama" : "auto",
                      })
                    }
                  />
                </div>
              </div>
            )}
          </div>

          {/* Quick Pick Already-Uploaded Library PDF (No Re-Upload Needed) */}
          {libraryDocs.length > 0 && onAttachLibraryDoc && (
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setLibPickerOpen((prev) => !prev);
                  setMenuOpen(false);
                  setModelOpen(false);
                }}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--text-muted)] hover:border-[var(--accent-blue)]/50 hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                title="Pick an already-uploaded PDF from your Library without re-uploading"
              >
                <FileText className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
                <span className="hidden sm:inline">Library PDFs</span>
                <ChevronDown className="h-3 w-3" />
              </button>

              {libPickerOpen && (
                <div
                  className={`absolute left-0 z-40 w-72 max-h-72 overflow-y-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2 ${
                    menuDirection === "down" ? "top-10" : "bottom-10"
                  }`}
                  style={{ boxShadow: "var(--shadow-popover)" }}
                >
                  <div className="flex items-center justify-between px-2 pb-1.5 mb-1 border-b border-[var(--border-subtle)]">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                      {activeSubject ? `${activeSubject} PDFs` : "All Library PDFs"}
                    </span>
                    <button
                      type="button"
                      onClick={() => setLibPickerOpen(false)}
                      className="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {(() => {
                    const scoped = activeSubject
                      ? libraryDocs.filter(
                          (d) => d.subject.toLowerCase() === activeSubject.toLowerCase()
                        )
                      : libraryDocs;
                    const list = scoped.length > 0 ? scoped : libraryDocs;
                    return list.map((doc) => {
                      const alreadyAttached = attachedDocs.some((a) => a.doc_id === doc.doc_id);
                      return (
                        <button
                          key={doc.doc_id}
                          type="button"
                          onClick={() => {
                            onAttachLibraryDoc(doc);
                            setLibPickerOpen(false);
                          }}
                          className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left text-xs transition-colors cursor-pointer ${
                            alreadyAttached
                              ? "bg-[var(--accent-blue)]/12 text-[var(--accent-blue)]"
                              : "text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]"
                          }`}
                        >
                          <div className="min-w-0">
                            <p className="truncate font-medium">{doc.file_name}</p>
                            <p className="text-[10px] text-[var(--text-muted)]">
                              {doc.subject} · {doc.page_count}p
                            </p>
                          </div>
                          {alreadyAttached && (
                            <span className="shrink-0 text-[10px] font-medium">Attached</span>
                          )}
                        </button>
                      );
                    });
                  })()}
                </div>
              )}
            </div>
          )}

          {/* Right Model/Mode dropdown + Send/Stop */}
          <div className="flex items-center gap-2">
            <div className="relative" ref={modelContainerRef}>
              <button
                type="button"
                onClick={() => setModelOpen((prev) => !prev)}
                className="inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <span>{activeModelOption.shortLabel}</span>
                <ChevronDown className="h-3.5 w-3.5" />
              </button>

              {modelOpen && (
                <div
                  className={`absolute right-0 z-40 w-48 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1 ${
                    menuDirection === "down" ? "top-10" : "bottom-10"
                  }`}
                  style={{ boxShadow: "var(--shadow-popover)" }}
                >
                  {MODEL_OPTIONS.map((opt) => {
                    const selected = opt.value === activeModelValue;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => handleModelSelect(opt.value)}
                        className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs transition-colors cursor-pointer ${
                          selected
                            ? "bg-[var(--accent-blue)]/15 text-[var(--accent-blue)] font-medium"
                            : "text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]"
                        }`}
                      >
                        <span>{opt.label}</span>
                        {selected && (
                          <span className="h-2 w-2 rounded-full bg-[var(--accent-blue)]" />
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {isStreaming ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="Stop response"
                className="flex h-9 w-9 items-center justify-center rounded-full bg-[var(--text-primary)] text-[var(--bg-canvas)] hover:opacity-85 transition-opacity cursor-pointer"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                disabled={!value.trim()}
                onClick={onSend}
                aria-label="Send message"
                className="flex h-9 w-9 items-center justify-center rounded-full bg-[var(--accent-blue)] text-white transition-all hover:opacity-90 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Study Chat | ELI5 | Exam Prep pill tabs directly under the composer */}
      <div className="mt-2.5 flex flex-wrap items-center justify-center gap-1.5 sm:gap-2">
        {(
          [
            { id: "study", label: "Study Chat", icon: Layers },
            { id: "eli5", label: "Explain Like I'm 5", icon: Baby },
            { id: "exam", label: "Exam Prep", icon: BookOpenCheck },
          ] as Array<{ id: StudyMode; label: string; icon: typeof Layers }>
        ).map((tab) => {
          const Icon = tab.icon;
          const active = preferences.studyMode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onUpdatePreferences({ studyMode: tab.id })}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                active
                  ? "border-[var(--accent-blue)]/50 bg-[var(--accent-blue)]/14 text-[var(--accent-blue)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-surface)]/70 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function ToggleMenuRow({
  icon,
  label,
  checked,
  onToggle,
}: {
  icon: React.ReactNode;
  label: string;
  checked: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onToggle}
      className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
    >
      <span className="flex items-center gap-2.5">
        <span className="text-[var(--text-muted)]">{icon}</span>
        <span>{label}</span>
      </span>
      <span
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
          checked ? "bg-[var(--accent-blue)]" : "bg-[var(--border-subtle)]"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
            checked ? "translate-x-4" : "translate-x-1"
          }`}
        />
      </span>
    </button>
  );
}
