"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Award,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  GitBranch,
  GraduationCap,
  Layers,
  Loader2,
  Menu,
  PanelLeftOpen,
  RotateCcw,
  Sparkles,
  StickyNote,
  XCircle,
} from "lucide-react";
import {
  fetchFlashcardReviews,
  generateQuiz,
  gradeQuiz,
  submitFlashcardReview,
} from "@/lib/api";
import { useLowPower3D } from "@/lib/useLowPower3D";
import type {
  ActivePdfTarget,
  DocumentItem,
  FlashcardItem,
  FlashcardReviewSchedule,
  LLMMode,
  ProviderPreference,
  QuizGenerateResponse,
  QuizGradeResponse,
  SM2Rating,
  TopicLinkItem,
} from "@/types/rag";

export type FlashcardStudioTab = "flashcards" | "quiz";

interface FlashcardsViewProps {
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  onOpenMobileDrawer: () => void;
  subjects: string[];
  documents: DocumentItem[];
  activeSubject: string | null;
  cards: FlashcardItem[];
  topicLinks: TopicLinkItem[];
  isGenerating: boolean;
  error: string | null;
  selectedSubject: string;
  topicInput: string;
  cardCount: number;
  lowPower3D?: boolean;
  llmMode?: LLMMode;
  provider?: ProviderPreference;
  studioTab?: FlashcardStudioTab;
  onStudioTabChange?: (tab: FlashcardStudioTab) => void;
  onSelectedSubjectChange: (subj: string) => void;
  onTopicInputChange: (topic: string) => void;
  onCardCountChange: (count: number) => void;
  onGenerate: () => void;
  onBackToChat: () => void;
  onOpenPdfTarget: (target: ActivePdfTarget) => void;
  onRateCard?: (card: FlashcardItem, status: "got_it" | "review_again") => void;
  onActivityUpdated?: () => void;
}

const DIFFICULTY_BADGES: Record<string, string> = {
  Easy: "border-emerald-500/35 bg-emerald-500/12 text-emerald-500",
  Medium: "border-amber-500/35 bg-amber-500/12 text-amber-500",
  Hard: "border-rose-500/35 bg-rose-500/12 text-rose-500",
};

function formatNextReview(schedule?: FlashcardReviewSchedule): string {
  if (!schedule) return "New card";
  if (schedule.interval_days <= 0) return "Due in 10m";
  if (schedule.interval_days === 1) return "Next: 1d";
  return `Next: ${schedule.interval_days}d · EF ${schedule.ease_factor.toFixed(1)}`;
}

export function FlashcardsView({
  sidebarCollapsed,
  onExpandSidebar,
  onOpenMobileDrawer,
  subjects,
  documents,
  cards,
  topicLinks,
  isGenerating,
  error,
  selectedSubject,
  topicInput,
  cardCount,
  lowPower3D,
  llmMode = "auto",
  provider = "auto",
  studioTab: controlledTab,
  onStudioTabChange,
  onSelectedSubjectChange,
  onTopicInputChange,
  onCardCountChange,
  onGenerate,
  onBackToChat,
  onOpenPdfTarget,
  onRateCard,
  onActivityUpdated,
}: FlashcardsViewProps) {
  const autoLowPower = useLowPower3D(lowPower3D);

  const [internalTab, setInternalTab] = useState<FlashcardStudioTab>("flashcards");
  const activeTab = controlledTab ?? internalTab;
  const setActiveTab = (tab: FlashcardStudioTab) => {
    setInternalTab(tab);
    onStudioTabChange?.(tab);
  };

  // Flashcards state
  const [currentIndex, setCurrentIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [cardPane, setCardPane] = useState<"card" | "notes">("card");
  const [parallax, setParallax] = useState({ rx: 0, ry: 0, gx: 50, gy: 50 });
  const [statuses, setStatuses] = useState<Record<string, SM2Rating>>({});
  const [schedules, setSchedules] = useState<
    Record<string, FlashcardReviewSchedule>
  >({});
  const [reviewSaving, setReviewSaving] = useState(false);

  // Quiz / Mock Exam state
  const [quizSubject, setQuizSubject] = useState<string>(
    selectedSubject || "all"
  );
  const [quizTopic, setQuizTopic] = useState<string>("");
  const [quizCount, setQuizCount] = useState<number>(7);
  const [quizLoading, setQuizLoading] = useState(false);
  const [quizError, setQuizError] = useState<string | null>(null);
  const [activeQuiz, setActiveQuiz] = useState<QuizGenerateResponse | null>(
    null
  );
  const [mcqAnswers, setMcqAnswers] = useState<Record<string, number>>({});
  const [textAnswers, setTextAnswers] = useState<Record<string, string>>({});
  const [grading, setGrading] = useState(false);
  const [quizResult, setQuizResult] = useState<QuizGradeResponse | null>(null);

  useEffect(() => {
    setQuizSubject(selectedSubject || "all");
  }, [selectedSubject]);

  useEffect(() => {
    let active = true;
    void fetchFlashcardReviews()
      .then((rows) => {
        if (!active) return;
        const map: Record<string, FlashcardReviewSchedule> = {};
        for (const r of rows) {
          map[r.card_id] = r;
        }
        setSchedules(map);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [cards]);

  useEffect(() => {
    setCurrentIndex(0);
    setFlipped(false);
    setCardPane("card");
    setStatuses({});
  }, [cards]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (activeTab !== "flashcards" || cardPane !== "card") return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (cards.length === 0) return;

      if (e.code === "Space") {
        e.preventDefault();
        setFlipped((prev) => !prev);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setFlipped(false);
        setCurrentIndex((prev) => Math.min(cards.length - 1, prev + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setFlipped(false);
        setCurrentIndex((prev) => Math.max(0, prev - 1));
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [activeTab, cardPane, cards.length]);

  const progress = useMemo(() => {
    let mastered = 0;
    let again = 0;
    for (const val of Object.values(statuses)) {
      if (val === "again") again += 1;
      else mastered += 1;
    }
    return { mastered, again };
  }, [statuses]);

  const activeCard = cards[currentIndex] || null;
  const activeSchedule = activeCard ? schedules[activeCard.id] : undefined;

  const rateSM2 = async (rating: SM2Rating) => {
    if (!activeCard || reviewSaving) return;
    setStatuses((prev) => ({ ...prev, [activeCard.id]: rating }));
    onRateCard?.(activeCard, rating === "again" ? "review_again" : "got_it");
    setReviewSaving(true);
    try {
      const updated = await submitFlashcardReview({
        card_id: activeCard.id,
        rating,
        subject:
          selectedSubject && selectedSubject !== "all"
            ? selectedSubject
            : undefined,
        topic: topicInput.trim() || undefined,
        front: activeCard.front,
      });
      setSchedules((prev) => ({ ...prev, [activeCard.id]: updated }));
      onActivityUpdated?.();
    } catch {
      // keep optimistic UI rating even if offline
    } finally {
      setReviewSaving(false);
    }

    if (currentIndex < cards.length - 1) {
      setFlipped(false);
      setCardPane("card");
      setCurrentIndex((prev) => prev + 1);
    }
  };

  const handleGenerateQuiz = async (e: React.FormEvent) => {
    e.preventDefault();
    if (quizLoading || documents.length === 0) return;
    setQuizLoading(true);
    setQuizError(null);
    setQuizResult(null);
    setMcqAnswers({});
    setTextAnswers({});
    try {
      const generated = await generateQuiz({
        subject: quizSubject && quizSubject !== "all" ? quizSubject : "all",
        topic: quizTopic.trim() || null,
        count: quizCount,
        mode: llmMode,
        provider,
      });
      setActiveQuiz(generated);
    } catch (err) {
      setQuizError(
        err instanceof Error ? err.message : "Failed to generate mock exam."
      );
    } finally {
      setQuizLoading(false);
    }
  };

  const handleGradeQuiz = async () => {
    if (!activeQuiz || grading) return;
    setGrading(true);
    setQuizError(null);
    try {
      const payload = activeQuiz.questions.map((q) => ({
        question_id: q.id,
        selected_option:
          q.question_type === "mcq" ? mcqAnswers[q.id] ?? null : null,
        text_answer:
          q.question_type === "short_answer" ? textAnswers[q.id] || "" : null,
      }));
      const graded = await gradeQuiz({
        quiz_id: activeQuiz.quiz_id,
        answers: payload,
        mode: llmMode,
        provider,
      });
      setQuizResult(graded);
      onActivityUpdated?.();
    } catch (err) {
      setQuizError(
        err instanceof Error ? err.message : "Failed to grade mock exam."
      );
    } finally {
      setGrading(false);
    }
  };

  const answeredCount = activeQuiz
    ? activeQuiz.questions.filter((q) =>
        q.question_type === "mcq"
          ? mcqAnswers[q.id] !== undefined
          : Boolean((textAnswers[q.id] || "").trim())
      ).length
    : 0;

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-[var(--bg-canvas)] overflow-hidden">
      {/* Header */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3 sm:px-4">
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
          <Layers className="h-4 w-4 text-[#3B82F6] shrink-0" />
          <h1 className="font-serif-display text-base sm:text-lg font-normal text-[var(--text-primary)] truncate">
            Study Studio
          </h1>
        </div>

        {/* Mode Switcher */}
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setActiveTab("flashcards")}
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-medium transition-colors cursor-pointer ${
                activeTab === "flashcards"
                  ? "bg-[var(--accent-blue)] text-white"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Layers className="h-3 w-3" />
              <span>Flashcards</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("quiz")}
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-medium transition-colors cursor-pointer ${
                activeTab === "quiz"
                  ? "bg-[var(--accent-blue)] text-white"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              }`}
            >
              <GraduationCap className="h-3 w-3" />
              <span>Quiz / Exam</span>
            </button>
          </div>

          <button
            type="button"
            onClick={onBackToChat}
            className="hidden sm:inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            Back to Chat
          </button>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto px-3.5 sm:px-4 py-5 sm:py-6">
        <div className="mx-auto max-w-[820px] space-y-6">
          {activeTab === "flashcards" ? (
            <>
              {/* Deck Generator Bar */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  onGenerate();
                }}
                className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-lg"
              >
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-end">
                  <div className="sm:col-span-3">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Subject
                    </label>
                    <select
                      value={selectedSubject}
                      onChange={(e) => onSelectedSubjectChange(e.target.value)}
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    >
                      <option value="all">All Subjects</option>
                      {subjects.map((subj) => (
                        <option key={subj} value={subj}>
                          {subj}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="sm:col-span-5">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Topic Focus (optional)
                    </label>
                    <input
                      type="text"
                      value={topicInput}
                      onChange={(e) => onTopicInputChange(e.target.value)}
                      placeholder="e.g. Process Scheduling, Automata"
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    />
                  </div>

                  <div className="sm:col-span-2">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Cards
                    </label>
                    <select
                      value={cardCount}
                      onChange={(e) => onCardCountChange(Number(e.target.value))}
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    >
                      <option value={5}>5</option>
                      <option value={10}>10</option>
                      <option value={15}>15</option>
                    </select>
                  </div>

                  <div className="sm:col-span-2">
                    <button
                      type="submit"
                      disabled={isGenerating || documents.length === 0}
                      className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#3B82F6] px-3 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-40 cursor-pointer"
                    >
                      {isGenerating ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5" />
                      )}
                      <span>{isGenerating ? "Building…" : "Generate"}</span>
                    </button>
                  </div>
                </div>

                {documents.length === 0 && (
                  <p className="mt-2.5 text-xs text-[var(--text-muted)]">
                    Upload at least one file first to generate flashcards, quick notes, and topic links.
                  </p>
                )}
              </form>

              {error && (
                <div
                  className="rounded-2xl border px-4 py-3 text-xs"
                  style={{
                    backgroundColor: "var(--badge-error-bg)",
                    borderColor: "var(--badge-error-border)",
                    color: "var(--badge-error-text)",
                  }}
                >
                  {error}
                </div>
              )}

              {/* Glassmorphism 3D Flip Card + Quick Notes */}
              {activeCard ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-medium text-[var(--text-primary)]">
                        Card {currentIndex + 1} of {cards.length}
                      </span>
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                          DIFFICULTY_BADGES[activeCard.difficulty] ||
                          DIFFICULTY_BADGES.Medium
                        }`}
                      >
                        {activeCard.difficulty}
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] text-[var(--text-muted)]">
                        <CalendarClock className="h-3 w-3 text-[var(--accent-blue)]" />
                        <span>{formatNextReview(activeSchedule)}</span>
                      </span>
                    </div>

                    {/* Per-card Quick Notes vs Card toggle */}
                    <div className="flex items-center gap-2">
                      <div className="inline-flex rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-0.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() => setCardPane("card")}
                          className={`rounded-full px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                            cardPane === "card"
                              ? "bg-[var(--accent-blue)] text-white"
                              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          3D Card
                        </button>
                        <button
                          type="button"
                          onClick={() => setCardPane("notes")}
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                            cardPane === "notes"
                              ? "bg-[var(--accent-blue)] text-white"
                              : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          <StickyNote className="h-3 w-3" />
                          <span>Quick Notes</span>
                        </button>
                      </div>

                      <span className="hidden sm:inline text-emerald-500">
                        Reviewed: {progress.mastered}
                      </span>
                      <span className="hidden sm:inline text-amber-500">
                        Again: {progress.again}
                      </span>
                    </div>
                  </div>

                  {cardPane === "notes" ? (
                    /* Quick Notes Drawer Panel right on Card */
                    <div className="rounded-3xl border border-[var(--accent-blue)]/40 bg-[var(--bg-surface)]/85 backdrop-blur-xl p-5 sm:p-6 shadow-xl space-y-4 min-h-[280px] flex flex-col justify-between">
                      <div className="space-y-3">
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-blue)]">
                            <StickyNote className="h-3.5 w-3.5" />
                            <span>Quick Revision Notes</span>
                          </span>
                          <span className="text-[11px] text-[var(--text-muted)]">
                            {activeCard.file_name} · p. {activeCard.page_number}
                          </span>
                        </div>

                        <h3 className="font-serif-display text-lg text-[var(--text-primary)]">
                          {activeCard.front}
                        </h3>

                        <ul className="space-y-2 text-xs sm:text-sm text-[var(--text-primary)]">
                          {(
                            activeCard.quick_notes?.bullets || [
                              activeCard.back,
                            ]
                          ).map((bullet, bIdx) => (
                            <li
                              key={bIdx}
                              className="flex items-start gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 px-3 py-2"
                            >
                              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--accent-blue)]" />
                              <span className="leading-relaxed">{bullet}</span>
                            </li>
                          ))}
                        </ul>

                        {activeCard.quick_notes?.key_formula_or_definition && (
                          <div className="rounded-2xl border border-[var(--accent-blue)]/35 bg-[var(--accent-blue)]/10 px-3.5 py-2.5">
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--accent-blue)]">
                              Key Formula / Definition
                            </div>
                            <p className="mt-1 font-mono-code text-xs sm:text-sm text-[var(--text-primary)]">
                              {activeCard.quick_notes.key_formula_or_definition}
                            </p>
                          </div>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
                        <button
                          type="button"
                          onClick={() => setCardPane("card")}
                          className="text-xs font-medium text-[var(--accent-blue)] hover:underline cursor-pointer"
                        >
                          Back to 3D Card
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            onOpenPdfTarget({
                              doc_id: activeCard.doc_id,
                              file_name: activeCard.file_name,
                              page_number: activeCard.page_number,
                              highlight_snippet: activeCard.back,
                            })
                          }
                          className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-0.5 text-[11px] text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] cursor-pointer"
                        >
                          <FileText className="h-3 w-3 opacity-75" />
                          <span>
                            {activeCard.file_name} · p. {activeCard.page_number}
                          </span>
                        </button>
                      </div>
                    </div>
                  ) : (
                    /* Glassmorphism 3D Flip + Parallax Card */
                    <div
                      onClick={() => setFlipped((prev) => !prev)}
                      onPointerMove={(e) => {
                        if (autoLowPower || e.pointerType === "touch") return;
                        const rect = e.currentTarget.getBoundingClientRect();
                        const px = (e.clientX - rect.left) / rect.width;
                        const py = (e.clientY - rect.top) / rect.height;
                        setParallax({
                          rx: (0.5 - py) * 7,
                          ry: (px - 0.5) * 9,
                          gx: Math.round(px * 100),
                          gy: Math.round(py * 100),
                        });
                      }}
                      onPointerLeave={() =>
                        setParallax({ rx: 0, ry: 0, gx: 50, gy: 50 })
                      }
                      className="cursor-pointer select-none"
                      style={{ perspective: "1200px" }}
                    >
                      <div
                        className="relative h-[280px] w-full transition-transform duration-500 ease-out"
                        style={{
                          transformStyle: "preserve-3d",
                          transform: autoLowPower
                            ? flipped
                              ? "rotateY(180deg)"
                              : "rotateY(0deg)"
                            : `${flipped ? "rotateY(180deg)" : "rotateY(0deg)"} rotateX(${parallax.rx}deg) rotateY(${parallax.ry}deg)`,
                        }}
                      >
                        {/* Front (Glassmorphism) */}
                        <div
                          className="absolute inset-0 flex flex-col justify-between rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 backdrop-blur-xl p-6 shadow-2xl"
                          style={{
                            backfaceVisibility: "hidden",
                            backgroundImage: autoLowPower
                              ? undefined
                              : `radial-gradient(circle at ${parallax.gx}% ${parallax.gy}%, rgba(59,130,246,0.14), transparent 62%)`,
                          }}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                              Prompt · Tap or Space to flip
                            </span>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setCardPane("notes");
                              }}
                              className="inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 px-2.5 py-0.5 text-[11px] text-[var(--accent-blue)] hover:border-[var(--accent-blue)]/50 cursor-pointer"
                            >
                              <StickyNote className="h-3 w-3" />
                              <span>Quick Notes</span>
                            </button>
                          </div>

                          <p className="font-serif-display text-xl sm:text-2xl text-center text-[var(--text-primary)] leading-snug px-3">
                            {activeCard.front}
                          </p>

                          <div className="flex justify-end text-[11px] text-[var(--text-muted)]">
                            <span>
                              {activeCard.file_name} · p. {activeCard.page_number}
                            </span>
                          </div>
                        </div>

                        {/* Back (Glassmorphism) */}
                        <div
                          className="absolute inset-0 flex flex-col justify-between rounded-3xl border border-[var(--accent-blue)]/45 bg-[var(--bg-sidebar)]/90 backdrop-blur-xl p-6 shadow-2xl"
                          style={{
                            backfaceVisibility: "hidden",
                            transform: "rotateY(180deg)",
                            backgroundImage: autoLowPower
                              ? undefined
                              : `radial-gradient(circle at ${parallax.gx}% ${parallax.gy}%, rgba(96,165,250,0.18), transparent 62%)`,
                          }}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--accent-blue)]">
                              Exam-Ready Answer
                            </span>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setCardPane("notes");
                              }}
                              className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-blue)]/40 bg-[var(--bg-canvas)]/70 px-2.5 py-0.5 text-[11px] text-[var(--accent-blue)] cursor-pointer"
                            >
                              <StickyNote className="h-3 w-3" />
                              <span>Quick Notes</span>
                            </button>
                          </div>

                          <p className="text-sm sm:text-[15px] leading-relaxed text-[var(--text-primary)] text-center px-3 overflow-y-auto">
                            {activeCard.back}
                          </p>

                          <div className="flex justify-end">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenPdfTarget({
                                  doc_id: activeCard.doc_id,
                                  file_name: activeCard.file_name,
                                  page_number: activeCard.page_number,
                                  highlight_snippet: activeCard.back,
                                });
                              }}
                              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-0.5 text-[11px] text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                            >
                              <FileText className="h-3 w-3 opacity-75" />
                              <span>
                                Fetched from {activeCard.file_name} · p.{" "}
                                {activeCard.page_number}
                              </span>
                            </button>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Navigation & SM-2 Spaced Repetition Buttons */}
                  <div className="flex flex-wrap items-center justify-between gap-2.5">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={currentIndex === 0}
                        onClick={() => {
                          setFlipped(false);
                          setCardPane("card");
                          setCurrentIndex((prev) => Math.max(0, prev - 1));
                        }}
                        className="inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-35 cursor-pointer"
                      >
                        <ArrowLeft className="h-3.5 w-3.5" />
                        <span>Prev</span>
                      </button>
                      <button
                        type="button"
                        disabled={currentIndex >= cards.length - 1}
                        onClick={() => {
                          setFlipped(false);
                          setCardPane("card");
                          setCurrentIndex((prev) =>
                            Math.min(cards.length - 1, prev + 1)
                          );
                        }}
                        className="inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-35 cursor-pointer"
                      >
                        <span>Next</span>
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {/* SM-2 Scheduling Buttons */}
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        disabled={reviewSaving}
                        onClick={() => void rateSM2("again")}
                        className="inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer"
                        style={{
                          backgroundColor: "var(--badge-error-bg)",
                          borderColor: "var(--badge-error-border)",
                          color: "var(--badge-error-text)",
                        }}
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        <span>Again (10m)</span>
                      </button>
                      <button
                        type="button"
                        disabled={reviewSaving}
                        onClick={() => void rateSM2("good")}
                        className="inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer"
                        style={{
                          backgroundColor: "var(--badge-info-bg)",
                          borderColor: "var(--badge-info-border)",
                          color: "var(--badge-info-text)",
                        }}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        <span>
                          Good ({activeSchedule && activeSchedule.repetitions >= 1 ? "6d+" : "1d"})
                        </span>
                      </button>
                      <button
                        type="button"
                        disabled={reviewSaving}
                        onClick={() => void rateSM2("easy")}
                        className="inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer"
                        style={{
                          backgroundColor: "var(--badge-success-bg)",
                          borderColor: "var(--badge-success-border)",
                          color: "var(--badge-success-text)",
                        }}
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        <span>
                          Easy ({activeSchedule && activeSchedule.repetitions >= 1 ? "10d+" : "4d"})
                        </span>
                      </button>
                    </div>
                  </div>
                </div>
              ) : !isGenerating ? (
                <div className="rounded-3xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/40 p-10 text-center">
                  <Layers className="mx-auto h-8 w-8 text-[#3B82F6]/70 mb-2" />
                  <p className="text-sm font-medium text-[var(--text-primary)]">
                    Ready to build a Glassmorphism study deck
                  </p>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Choose a subject or topic above and click Generate for 3D flashcards, Quick Notes, and SM-2 scheduling.
                  </p>
                </div>
              ) : null}

              {/* Topic Connections Graph List */}
              {topicLinks.length > 0 && (
                <section className="space-y-3 pt-2">
                  <div className="flex items-center gap-2">
                    <GitBranch className="h-4 w-4 text-[#60A5FA]" />
                    <h2 className="font-serif-display text-lg font-normal text-[var(--text-primary)]">
                      Topic Connections
                    </h2>
                  </div>

                  <div className="space-y-2.5">
                    {topicLinks.map((link, idx) => (
                      <div
                        key={`${link.from_topic}-${link.to_topic}-${idx}`}
                        className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 p-3.5 space-y-1.5"
                      >
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <button
                            type="button"
                            onClick={() =>
                              onOpenPdfTarget({
                                doc_id: link.from_doc_id,
                                file_name: link.from_file,
                                page_number: link.from_page,
                                highlight_snippet: link.explanation,
                              })
                            }
                            title={`${link.from_file} · p. ${link.from_page}`}
                            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-0.5 font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                          >
                            <span>{link.from_topic}</span>
                            <span className="opacity-75">
                              [p. {link.from_page}]
                            </span>
                          </button>

                          <span className="font-mono-code text-[11px] text-[var(--accent-blue)]">
                            --{link.relation}--&gt;
                          </span>

                          <button
                            type="button"
                            onClick={() =>
                              onOpenPdfTarget({
                                doc_id: link.to_doc_id,
                                file_name: link.to_file,
                                page_number: link.to_page,
                                highlight_snippet: link.explanation,
                              })
                            }
                            title={`${link.to_file} · p. ${link.to_page}`}
                            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-0.5 font-medium text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                          >
                            <span>{link.to_topic}</span>
                            <span className="opacity-75">
                              [p. {link.to_page}]
                            </span>
                          </button>
                        </div>

                        {link.explanation && (
                          <p className="text-xs leading-relaxed text-[var(--text-muted)]">
                            {link.explanation}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </>
          ) : (
            /* ── VTU-Style Quiz & Mock Exam Studio ──────────────────────────── */
            <div className="space-y-5">
              <form
                onSubmit={handleGenerateQuiz}
                className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-lg"
              >
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-end">
                  <div className="sm:col-span-3">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Subject
                    </label>
                    <select
                      value={quizSubject}
                      onChange={(e) => setQuizSubject(e.target.value)}
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    >
                      <option value="all">All Subjects</option>
                      {subjects.map((subj) => (
                        <option key={subj} value={subj}>
                          {subj}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="sm:col-span-4">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Unit / Topic (optional)
                    </label>
                    <input
                      type="text"
                      value={quizTopic}
                      onChange={(e) => setQuizTopic(e.target.value)}
                      placeholder="e.g. Module 2, COCOMO, Deadlocks"
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    />
                  </div>

                  <div className="sm:col-span-2">
                    <label className="block text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)] mb-1">
                      Questions
                    </label>
                    <select
                      value={quizCount}
                      onChange={(e) => setQuizCount(Number(e.target.value))}
                      className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                    >
                      <option value={5}>5 Qs</option>
                      <option value={7}>7 Qs</option>
                      <option value={10}>10 Qs</option>
                    </select>
                  </div>

                  <div className="sm:col-span-3">
                    <button
                      type="submit"
                      disabled={quizLoading || documents.length === 0}
                      className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#3B82F6] px-3 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-40 cursor-pointer"
                    >
                      {quizLoading ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <ClipboardCheck className="h-3.5 w-3.5" />
                      )}
                      <span>
                        {quizLoading ? "Generating Exam…" : "Start Mock Exam"}
                      </span>
                    </button>
                  </div>
                </div>
              </form>

              {quizError && (
                <div
                  className="rounded-2xl border px-4 py-3 text-xs"
                  style={{
                    backgroundColor: "var(--badge-error-bg)",
                    borderColor: "var(--badge-error-border)",
                    color: "var(--badge-error-text)",
                  }}
                >
                  {quizError}
                </div>
              )}

              {quizResult ? (
                /* Score Breakdown & Weak Topics */
                <div className="space-y-4">
                  <div className="rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 sm:p-6 shadow-xl space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]">
                          <Award className="h-6 w-6" />
                        </div>
                        <div>
                          <h2 className="font-serif-display text-xl text-[var(--text-primary)]">
                            Mock Exam Results — {quizResult.subject}
                          </h2>
                          <p className="text-xs text-[var(--text-muted)]">
                            Scored {quizResult.earned_marks} / {quizResult.total_marks} marks
                          </p>
                        </div>
                      </div>

                      <div className="rounded-2xl border border-[var(--accent-blue)]/40 bg-[var(--accent-blue)]/15 px-4 py-2 text-center">
                        <div className="font-serif-display text-2xl font-medium text-[var(--accent-blue)]">
                          {quizResult.score_percent}%
                        </div>
                      </div>
                    </div>

                    {quizResult.weak_topics.length > 0 && (
                      <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-3.5 space-y-1.5">
                        <div className="text-xs font-medium text-amber-400">
                          Weak Topics Logged to Student Dashboard:
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {quizResult.weak_topics.map((wt) => (
                            <span
                              key={wt}
                              className="rounded-full border border-amber-500/35 bg-[var(--bg-canvas)]/80 px-2.5 py-0.5 text-[11px] text-[var(--text-primary)]"
                            >
                              {wt}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="space-y-3">
                    {quizResult.breakdown.map((item, idx) => (
                      <div
                        key={item.question_id}
                        className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 p-4 space-y-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <div className="flex items-center gap-2 font-medium text-[var(--text-primary)]">
                            {item.is_correct ? (
                              <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0" />
                            ) : (
                              <XCircle className="h-4 w-4 text-rose-500 shrink-0" />
                            )}
                            <span>
                              Q{idx + 1}. {item.topic}
                            </span>
                          </div>
                          <span className="font-mono-code text-[11px] text-[var(--text-muted)]">
                            {item.earned_marks} / {item.marks} marks
                          </span>
                        </div>

                        <p className="text-sm text-[var(--text-primary)]">
                          {item.question}
                        </p>
                        <p className="text-xs text-[var(--text-muted)]">
                          <span className="font-medium text-[var(--text-primary)]">
                            Model Answer:
                          </span>{" "}
                          {item.expected_answer}
                        </p>
                        <p className="text-xs text-[var(--accent-blue)]">
                          {item.feedback}
                        </p>

                        <button
                          type="button"
                          onClick={() =>
                            onOpenPdfTarget({
                              doc_id: item.doc_id,
                              file_name: item.file_name,
                              page_number: item.page_number,
                              highlight_snippet: item.expected_answer,
                            })
                          }
                          className="inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2.5 py-0.5 text-[11px] text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] cursor-pointer"
                        >
                          <FileText className="h-3 w-3 opacity-75" />
                          <span>
                            {item.file_name} · p. {item.page_number}
                          </span>
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              ) : activeQuiz ? (
                /* Interactive Exam Paper */
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs">
                    <span className="font-medium text-[var(--text-primary)]">
                      {activeQuiz.subject} VTU Mock Exam ·{" "}
                      {activeQuiz.questions.length} Questions ({activeQuiz.total_marks} Marks)
                    </span>
                    <span className="text-[var(--text-muted)]">
                      Answered {answeredCount} / {activeQuiz.questions.length}
                    </span>
                  </div>

                  {activeQuiz.questions.map((q, idx) => (
                    <div
                      key={q.id}
                      className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/85 p-4 space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex items-center gap-2">
                          <span className="rounded-full bg-[var(--accent-blue)]/15 px-2 py-0.5 font-medium text-[var(--accent-blue)]">
                            {q.question_type === "mcq" ? "MCQ" : "Short Answer"}
                          </span>
                          <span className="text-[var(--text-muted)]">
                            {q.topic}
                          </span>
                        </div>
                        <span className="font-mono-code font-medium text-[var(--text-primary)]">
                          [{q.marks} {q.marks === 1 ? "Mark" : "Marks"}]
                        </span>
                      </div>

                      <p className="text-sm font-medium text-[var(--text-primary)] leading-snug">
                        Q{idx + 1}. {q.question}
                      </p>

                      {q.question_type === "mcq" ? (
                        <div className="grid grid-cols-1 gap-2">
                          {q.options.map((opt, optIdx) => {
                            const selected = mcqAnswers[q.id] === optIdx;
                            return (
                              <button
                                key={optIdx}
                                type="button"
                                onClick={() =>
                                  setMcqAnswers((prev) => ({
                                    ...prev,
                                    [q.id]: optIdx,
                                  }))
                                }
                                className={`flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-left text-xs sm:text-sm transition-colors cursor-pointer ${
                                  selected
                                    ? "border-[var(--accent-blue)] bg-[var(--accent-blue)]/15 text-[var(--text-primary)]"
                                    : "border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                                }`}
                              >
                                <span className="mt-0.5 font-mono-code text-[11px] font-semibold">
                                  {String.fromCharCode(65 + optIdx)}.
                                </span>
                                <span>{opt}</span>
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <textarea
                          rows={3}
                          value={textAnswers[q.id] || ""}
                          onChange={(e) =>
                            setTextAnswers((prev) => ({
                              ...prev,
                              [q.id]: e.target.value,
                            }))
                          }
                          placeholder="Write your VTU short-answer response with key terms / formulas…"
                          className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-xs sm:text-sm text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
                        />
                      )}
                    </div>
                  ))}

                  <div className="flex justify-end">
                    <button
                      type="button"
                      disabled={grading}
                      onClick={() => void handleGradeQuiz()}
                      className="inline-flex items-center gap-2 rounded-2xl bg-[var(--accent-blue)] px-5 py-2.5 text-xs sm:text-sm font-medium text-white hover:opacity-90 disabled:opacity-50 cursor-pointer"
                    >
                      {grading ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <BookOpen className="h-4 w-4" />
                      )}
                      <span>
                        {grading ? "Grading Exam…" : "Submit & Grade Exam"}
                      </span>
                    </button>
                  </div>
                </div>
              ) : !quizLoading ? (
                <div className="rounded-3xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)]/40 p-10 text-center">
                  <GraduationCap className="mx-auto h-8 w-8 text-[#3B82F6]/70 mb-2" />
                  <p className="text-sm font-medium text-[var(--text-primary)]">
                    VTU-Style Mock Exam Studio
                  </p>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">
                    Generate 5–10 mixed MCQs and short-answer questions from your indexed PDFs with automated rubric grading and weak-area tracking.
                  </p>
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
