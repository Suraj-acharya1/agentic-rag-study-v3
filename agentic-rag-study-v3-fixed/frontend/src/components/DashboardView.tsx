"use client";

import React, { useMemo, useRef } from "react";
import {
  AlertTriangle,
  Award,
  BookOpen,
  FileText,
  Flame,
  FolderUp,
  GraduationCap,
  Layers,
  Menu,
  MessageSquare,
  PanelLeftOpen,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { getTimeAwareGreeting } from "@/components/LoginView";
import { OrbAssistant } from "@/components/OrbAssistant";
import { ACCEPTED_UPLOAD_EXTENSIONS } from "@/lib/api";
import type { AuthUser, DashboardSummary } from "@/types/rag";

interface DashboardViewProps {
  user: AuthUser;
  dashboard: DashboardSummary | null;
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  onOpenMobileDrawer: () => void;
  onStartStudying: (subject?: string | null) => void;
  onUploadFiles: (files: FileList, subject: string) => Promise<void>;
  onSummarizeSubject: (subject: string) => void;
  onQuizSubject: (subject: string) => void;
  onFlashcardsSubject: (subject: string, topic?: string) => void;
  activeSubject: string | null;
}

export function DashboardView({
  user,
  dashboard,
  sidebarCollapsed,
  onExpandSidebar,
  onOpenMobileDrawer,
  onStartStudying,
  onUploadFiles,
  onSummarizeSubject,
  onQuizSubject,
  onFlashcardsSubject,
  activeSubject,
}: DashboardViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const greeting = useMemo(
    () => getTimeAwareGreeting(user.display_name),
    [user.display_name]
  );

  const subjects = dashboard?.subjects || [];
  const evalMetrics = dashboard?.evaluation || {
    avg_citation_confidence: 0,
    groundedness_rate: 100,
    total_answers: 0,
    thumbs_up: 0,
    thumbs_down: 0,
    feedback_total: 0,
  };
  const weakAreas = dashboard?.weak_areas || [];

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-[var(--bg-canvas)] overflow-hidden">
      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPTED_UPLOAD_EXTENSIONS}
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            void onUploadFiles(e.target.files, activeSubject || "General");
            e.target.value = "";
          }
        }}
      />

      {/* Top Bar */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border-subtle)] px-3 sm:px-4">
        <div className="flex items-center gap-2 min-w-0">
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
              className="hidden md:inline-flex rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}
          <span className="text-xs font-medium uppercase tracking-wider text-[var(--text-muted)] truncate">
            Student Dashboard
          </span>
        </div>

        <button
          type="button"
          onClick={() => onStartStudying(activeSubject)}
          className="inline-flex items-center gap-1.5 rounded-full bg-[var(--accent-blue)] px-3.5 py-1.5 text-xs font-medium text-white hover:opacity-90 transition-opacity cursor-pointer"
        >
          <MessageSquare className="h-3.5 w-3.5" />
          <span>Start Studying</span>
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-3.5 py-5 sm:px-6 sm:py-7">
        <div className="mx-auto max-w-5xl space-y-6">
          {/* Greeting Hero + Quick Action Bar */}
          <section
            className="ambient-empty-glow rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 sm:p-7"
            style={{ boxShadow: "var(--shadow-composer)" }}
          >
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-center gap-4 min-w-0">
                <OrbAssistant state="idle" size={56} className="shrink-0" />
                <div className="min-w-0">
                  <h1 className="font-serif-display text-2xl sm:text-4xl font-normal tracking-tight text-[var(--text-primary)]">
                    {greeting}
                  </h1>
                  <p className="mt-1.5 text-xs sm:text-sm text-[var(--text-muted)]">
                    Pick up where you left off across your subject folders, flashcards, and grounded notes.
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                <button
                  type="button"
                  onClick={() => onStartStudying(activeSubject)}
                  className="inline-flex min-h-[42px] items-center gap-2 rounded-2xl bg-[var(--accent-blue)] px-4 py-2 text-xs sm:text-sm font-medium text-white hover:opacity-90 transition-opacity cursor-pointer"
                >
                  <Sparkles className="h-4 w-4" />
                  <span>Start Studying</span>
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex min-h-[42px] items-center gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-2 text-xs sm:text-sm font-medium text-[var(--text-primary)] hover:border-[var(--accent-blue)]/50 transition-colors cursor-pointer"
                >
                  <FolderUp className="h-4 w-4 text-[var(--accent-blue)]" />
                  <span>Drop / Upload Files</span>
                </button>
              </div>
            </div>
          </section>

          {/* Study Streak, Progress & Trust Metrics Row */}
          <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Study Streak & Progress Tracker */}
            <div className="rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Flame className="h-4 w-4 text-[var(--accent-coral)]" />
                  <h2 className="font-serif-display text-lg font-normal text-[var(--text-primary)]">
                    Study Streak &amp; Progress
                  </h2>
                </div>
                <span
                  className="rounded-full border px-2.5 py-0.5 text-xs font-medium"
                  style={{
                    backgroundColor: "var(--badge-warn-bg)",
                    borderColor: "var(--badge-warn-border)",
                    color: "var(--badge-warn-text)",
                  }}
                >
                  {dashboard?.streak_days ?? 0} day streak
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                <MetricTile
                  label="Days Studied"
                  value={String(dashboard?.total_active_days ?? 0)}
                />
                <MetricTile
                  label="Cards Mastered"
                  value={String(dashboard?.cards_mastered ?? 0)}
                />
                <MetricTile
                  label="Quizzes Scored"
                  value={
                    dashboard?.avg_quiz_score != null
                      ? `${dashboard.quizzes_scored} (${dashboard.avg_quiz_score}%)`
                      : String(dashboard?.quizzes_scored ?? 0)
                  }
                />
              </div>
            </div>

            {/* Evaluation & Trust Metrics Card */}
            <div className="rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-[var(--accent-blue)]" />
                  <h2 className="font-serif-display text-lg font-normal text-[var(--text-primary)]">
                    Evaluation &amp; Trust Metrics
                  </h2>
                </div>
                <span
                  className="rounded-full border px-2.5 py-0.5 text-xs font-medium"
                  style={{
                    backgroundColor: "var(--badge-success-bg)",
                    borderColor: "var(--badge-success-border)",
                    color: "var(--badge-success-text)",
                  }}
                >
                  {evalMetrics.groundedness_rate}% Grounded
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                <MetricTile
                  label="Citation Conf."
                  value={
                    evalMetrics.avg_citation_confidence > 0
                      ? `${Math.round(evalMetrics.avg_citation_confidence * 100)}%`
                      : "—"
                  }
                />
                <MetricTile
                  label="Answers Logged"
                  value={String(evalMetrics.total_answers)}
                />
                <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    Feedback Dataset
                  </div>
                  <div className="mt-1 flex items-center gap-2.5 text-sm font-semibold text-[var(--text-primary)]">
                    <span className="inline-flex items-center gap-1 text-emerald-500">
                      <ThumbsUp className="h-3.5 w-3.5" />
                      {evalMetrics.thumbs_up}
                    </span>
                    <span className="inline-flex items-center gap-1 text-rose-500">
                      <ThumbsDown className="h-3.5 w-3.5" />
                      {evalMetrics.thumbs_down}
                    </span>
                  </div>
                </div>
              </div>

              {evalMetrics.ragas_benchmark ? (
                <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 p-3 space-y-2">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-[var(--text-primary)]">
                      RAGAS Eval: Base vs. Fine-Tuned ({evalMetrics.ragas_benchmark.sample_count} Qs)
                    </span>
                    <span className="font-mono-code text-[10px] text-[var(--accent-blue)]">
                      {evalMetrics.ragas_benchmark.finetuned_model.llm}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                    {(
                      [
                        ["Faithfulness", "faithfulness"],
                        ["Ctx Precision", "context_precision"],
                        ["Ctx Recall", "context_recall"],
                        ["Page Hit@5", "page_hit_at_5"],
                      ] as const
                    ).map(([label, key]) => {
                      const bm = evalMetrics.ragas_benchmark!;
                      const ftVal = Math.round(bm.finetuned_model[key] * 100);
                      const delta = Math.round(bm.deltas[key] * 100);
                      return (
                        <div
                          key={key}
                          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5"
                        >
                          <div className="text-[10px] text-[var(--text-muted)]">
                            {label}
                          </div>
                          <div className="mt-0.5 flex items-baseline justify-between gap-1 font-semibold text-[var(--text-primary)]">
                            <span>{ftVal}%</span>
                            <span
                              className={`text-[10px] ${
                                delta >= 0 ? "text-emerald-500" : "text-rose-500"
                              }`}
                            >
                              {delta >= 0 ? `+${delta}%` : `${delta}%`}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <p className="text-[11px] text-[var(--text-muted)]">
                  Run <code className="font-mono-code text-[var(--text-primary)]">python ml_finetuning/evaluate_ragas.py</code> to compare Base vs. Fine-Tuned Faithfulness, Context Precision, Recall &amp; Page Hit@5 here.
                </p>
              )}
            </div>
          </section>

          {/* Subject Folders Grid */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-[var(--accent-blue)]" />
                <h2 className="font-serif-display text-xl font-normal text-[var(--text-primary)]">
                  Subject Folders
                </h2>
              </div>
              <span className="text-xs text-[var(--text-muted)]">
                {subjects.length} folder{subjects.length === 1 ? "" : "s"}
              </span>
            </div>

            {subjects.length === 0 ? (
              <div className="rounded-3xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/50 p-8 text-center">
                <FileText className="mx-auto mb-2 h-8 w-8 text-[var(--accent-blue)]/70" />
                <p className="text-sm font-medium text-[var(--text-primary)]">
                  No subject folders yet
                </p>
                <p className="mt-1 text-xs text-[var(--text-muted)]">
                  Upload your first PDF, PPTX, DOCX, or Image to automatically organize a Subject folder.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
                {subjects.map((subj) => (
                  <div
                    key={subj.subject}
                    className="flex flex-col justify-between rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4.5 hover:border-[var(--accent-blue)]/50 transition-colors"
                  >
                    <div>
                      <button
                        type="button"
                        onClick={() => onStartStudying(subj.subject)}
                        className="flex w-full items-start justify-between gap-2 text-left cursor-pointer"
                      >
                        <div className="min-w-0">
                          <h3 className="truncate text-base font-semibold text-[var(--text-primary)]">
                            {subj.subject}
                          </h3>
                          <p className="mt-1 text-xs text-[var(--text-muted)]">
                            {subj.document_count} file
                            {subj.document_count === 1 ? "" : "s"} ·{" "}
                            {subj.chat_count} chat
                            {subj.chat_count === 1 ? "" : "s"}
                          </p>
                        </div>
                        <span className="rounded-full bg-[var(--accent-blue)]/15 px-2 py-0.5 text-[11px] font-medium text-[var(--accent-blue)] shrink-0">
                          {subj.total_pages}p
                        </span>
                      </button>
                    </div>

                    <div className="mt-4 flex flex-wrap gap-1.5 border-t border-[var(--border-subtle)] pt-3">
                      <button
                        type="button"
                        disabled={subj.document_count === 0}
                        onClick={() => onSummarizeSubject(subj.subject)}
                        className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] disabled:opacity-40 cursor-pointer"
                      >
                        <Sparkles className="h-3 w-3 text-[var(--accent-blue)]" />
                        <span>Summarize</span>
                      </button>
                      <button
                        type="button"
                        disabled={subj.document_count === 0}
                        onClick={() => onQuizSubject(subj.subject)}
                        className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] disabled:opacity-40 cursor-pointer"
                      >
                        <GraduationCap className="h-3 w-3 text-[var(--accent-coral)]" />
                        <span>Quiz</span>
                      </button>
                      <button
                        type="button"
                        disabled={subj.document_count === 0}
                        onClick={() => onFlashcardsSubject(subj.subject)}
                        className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] disabled:opacity-40 cursor-pointer"
                      >
                        <Layers className="h-3 w-3 text-[var(--accent-blue)]" />
                        <span>Flashcards</span>
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Weak-Area Tracker */}
          <section className="rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-amber-500" />
                <h2 className="font-serif-display text-lg font-normal text-[var(--text-primary)]">
                  Weak-Area Tracker
                </h2>
              </div>
              <span className="text-xs text-[var(--text-muted)]">
                Topics needing extra review
              </span>
            </div>

            {weakAreas.length === 0 ? (
              <div className="flex items-center gap-2.5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/50 px-4 py-3 text-xs text-[var(--text-muted)]">
                <Award className="h-4 w-4 shrink-0 text-emerald-500" />
                <span>
                  No weak areas flagged yet. Mark tricky flashcards as &ldquo;Review again&rdquo; to track topics here.
                </span>
              </div>
            ) : (
              <div className="space-y-2">
                {weakAreas.map((item) => (
                  <div
                    key={`${item.subject}-${item.topic}`}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 px-4 py-3"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span className="truncate text-sm font-medium text-[var(--text-primary)]">
                          {item.topic}
                        </span>
                        <span className="rounded-full bg-[var(--accent-blue)]/15 px-2 py-0.5 text-[10px] font-medium text-[var(--accent-blue)]">
                          {item.subject}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                        Marked review again {item.review_again_count} time
                        {item.review_again_count === 1 ? "" : "s"}
                        {item.low_quiz_count > 0
                          ? ` · ${item.low_quiz_count} low quiz score(s)`
                          : ""}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        onFlashcardsSubject(item.subject, item.topic)
                      }
                      className="rounded-xl border border-[var(--border-pill)] bg-[var(--bg-pill)] px-3 py-1.5 text-xs font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                    >
                      Practice Topic
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2.5">
      <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] truncate">
        {label}
      </div>
      <div className="mt-1 text-base sm:text-lg font-semibold text-[var(--text-primary)] truncate">
        {value}
      </div>
    </div>
  );
}
