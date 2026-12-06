"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FileText, FolderUp, Image as ImageIcon, Loader2, X } from "lucide-react";
import { Sidebar, type WorkspaceModalKind } from "@/components/Sidebar";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { DashboardView } from "@/components/DashboardView";
import {
  FlashcardsView,
  type FlashcardStudioTab,
} from "@/components/FlashcardsView";
import { LoginView } from "@/components/LoginView";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { PdfArtifactPanel } from "@/components/PdfArtifactPanel";
import { WorkspaceModals } from "@/components/WorkspaceModals";
import {
  createShare,
  createSubjectFolder,
  deleteConversationApi,
  deleteDocument,
  deleteSavedCitationFromBackend,
  fetchSavedCitations,
  saveCitationToBackend,
  deleteSubjectFolder,
  enqueueUpload,
  fetchConversations,
  fetchDashboard,
  fetchDocuments,
  fetchHealth,
  fetchMe,
  fetchShare,
  generateFlashcards,
  logout as apiLogout,
  patchConversation,
  recordStudyActivity,
  renameSubject,
  setUnauthorizedHandler,
  streamChat,
  submitFeedback,
  watchUploadJob,
} from "@/lib/api";
import {
  clearAuthSession,
  DEFAULT_PREFERENCES,
  loadAuthToken,
  loadChats,
  loadCustomSubjects,
  loadPinnedSubjects,
  loadPreferences,
  loadSavedCitations,
  loadStoredAuthUser,
  saveAuthSession,
  saveChats,
  saveCustomSubjects,
  savePinnedSubjects,
  savePreferences,
  saveSavedCitations,
} from "@/lib/storage";
import type {
  ActivePdfTarget,
  AuthSessionResponse,
  AuthUser,
  ChatHistoryItem,
  ChatMessage,
  ChatThread,
  CitationItem,
  DashboardSummary,
  DocumentItem,
  FlashcardItem,
  HealthResponse,
  SavedCitation,
  SharePayload,
  StudyMode,
  ToastNotification,
  TopicLinkItem,
  UploadJobStatus,
  UserPreferences,
} from "@/types/rag";

function createId(): string {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function downloadBlob(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function slugifyTitle(raw: string): string {
  return (
    raw
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "studyrag-chat"
  );
}

export default function HomePage() {
  const [hydrated, setHydrated] = useState(false);
  const [authChecking, setAuthChecking] = useState(true);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [chats, setChats] = useState<ChatThread[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [customSubjects, setCustomSubjects] = useState<string[]>([]);
  const [pinnedSubjects, setPinnedSubjects] = useState<string[]>([]);
  const [activeSubject, setActiveSubject] = useState<string | null>(null);
  const [savedCitations, setSavedCitations] = useState<SavedCitation[]>([]);
  const [preferences, setPreferences] =
    useState<UserPreferences>(DEFAULT_PREFERENCES);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [dashboard, setDashboard] = useState<DashboardSummary | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [activeModal, setActiveModal] = useState<WorkspaceModalKind>(null);
  const [isPdfPanelOpen, setIsPdfPanelOpen] = useState(false);
  const [activePdfTarget, setActivePdfTarget] =
    useState<ActivePdfTarget | null>(null);

  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [attachedDocs, setAttachedDocs] = useState<DocumentItem[]>([]);
  const [uploadJobs, setUploadJobs] = useState<UploadJobStatus[]>([]);
  const [isDraggingFiles, setIsDraggingFiles] = useState(false);
  const dragDepthRef = useRef(0);

  const [sharedView, setSharedView] = useState<SharePayload | null>(null);

  const [activeView, setActiveView] = useState<
    "dashboard" | "chat" | "flashcards"
  >("dashboard");
  const [flashcardCards, setFlashcardCards] = useState<FlashcardItem[]>([]);
  const [flashcardLinks, setFlashcardLinks] = useState<TopicLinkItem[]>([]);
  const [flashcardGenerating, setFlashcardGenerating] = useState(false);
  const [flashcardError, setFlashcardError] = useState<string | null>(null);
  const [flashcardSubject, setFlashcardSubject] = useState<string>("all");
  const [flashcardTopic, setFlashcardTopic] = useState<string>("");
  const [flashcardCount, setFlashcardCount] = useState<number>(8);
  const [flashcardDocIds, setFlashcardDocIds] = useState<string[]>([]);
  const [studioTab, setStudioTab] = useState<FlashcardStudioTab>("flashcards");
  const [toast, setToast] = useState<ToastNotification | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const showToast = useCallback(
    (message: string, variant: ToastNotification["variant"] = "success") => {
      if (toastTimerRef.current) {
        clearTimeout(toastTimerRef.current);
      }
      setToast({ id: createId(), message, variant });
      toastTimerRef.current = setTimeout(() => {
        setToast(null);
      }, 4500);
    },
    []
  );

  const resetUserState = useCallback(() => {
    setChats([]);
    setActiveChatId(null);
    setCustomSubjects([]);
    setPinnedSubjects([]);
    setActiveSubject(null);
    setSavedCitations([]);
    setDocuments([]);
    setDashboard(null);
    setAttachedDocs([]);
    setUploadJobs([]);
    setActivePdfTarget(null);
    setIsPdfPanelOpen(false);
    setFlashcardCards([]);
    setFlashcardLinks([]);
  }, []);

  const refreshBackendData = useCallback(async () => {
    const [docsRes, healthRes, dashRes, convRes, citRes] = await Promise.allSettled([
      fetchDocuments(),
      fetchHealth(),
      fetchDashboard(),
      fetchConversations(),
      fetchSavedCitations(),
    ]);
    if (docsRes.status === "fulfilled") {
      setDocuments(docsRes.value);
      setCustomSubjects((prev) => {
        const merged = new Set(prev);
        for (const d of docsRes.value) {
          if (d.subject) merged.add(d.subject);
        }
        return Array.from(merged);
      });
    }
    if (healthRes.status === "fulfilled") {
      setHealth(healthRes.value);
    } else {
      setHealth(null);
    }
    if (dashRes.status === "fulfilled") {
      setDashboard(dashRes.value);
      if (dashRes.value?.subjects) {
        setCustomSubjects((prev) => {
          const merged = new Set(prev);
          for (const s of dashRes.value.subjects) {
            merged.add(s.subject);
          }
          return Array.from(merged);
        });
        setPinnedSubjects((prev) => {
          const merged = new Set(prev);
          for (const s of dashRes.value.subjects) {
            if (s.pinned) merged.add(s.subject);
          }
          return Array.from(merged);
        });
      }
    }
    if (convRes.status === "fulfilled" && convRes.value.length > 0) {
      setChats(convRes.value);
    }
    if (citRes.status === "fulfilled" && citRes.value.length > 0) {
      setSavedCitations(citRes.value);
    }
  }, []);

  const loadUserScopedWorkspace = useCallback(
    async (user: AuthUser) => {
      setChats(loadChats(user.user_id));
      setCustomSubjects(loadCustomSubjects(user.user_id));
      setPinnedSubjects(loadPinnedSubjects(user.user_id));
      setSavedCitations(loadSavedCitations(user.user_id));
      await refreshBackendData();
    },
    [refreshBackendData]
  );

  useEffect(() => {
    setUnauthorizedHandler(() => {
      clearAuthSession();
      setAuthUser(null);
      resetUserState();
    });
    return () => setUnauthorizedHandler(null);
  }, [resetUserState]);

  useEffect(() => {
    setPreferences(loadPreferences());
    setHydrated(true);

    // Check read-only share URL first
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const shareId = params.get("share");
      if (shareId) {
        fetchShare(shareId)
          .then((payload) => setSharedView(payload))
          .catch(() => {
            showToast("Shared conversation link could not be loaded.", "error");
          });
      } else if (window.location.hash.startsWith("#share=")) {
        try {
          const b64 = window.location.hash.slice(7);
          const decoded = decodeURIComponent(escape(atob(b64)));
          const parsed = JSON.parse(decoded) as SharePayload;
          if (parsed && Array.isArray(parsed.messages)) {
            setSharedView(parsed);
          }
        } catch {
          // ignore malformed share hash
        }
      }
    }

    const storedUser = loadStoredAuthUser();
    const token = loadAuthToken();
    if (storedUser && !token) {
      // Cookie-only or stale check
    }

    fetchMe()
      .then(async (verifiedUser) => {
        setAuthUser(verifiedUser);
        await loadUserScopedWorkspace(verifiedUser);
      })
      .catch(() => {
        clearAuthSession();
        setAuthUser(null);
      })
      .finally(() => {
        setAuthChecking(false);
      });
  }, [loadUserScopedWorkspace, showToast]);

  useEffect(() => {
    if (!hydrated) return;
    document.documentElement.setAttribute("data-theme", preferences.theme);
    savePreferences(preferences);
  }, [preferences, hydrated]);

  useEffect(() => {
    if (!hydrated || !authUser) return;
    saveChats(chats, authUser.user_id);
  }, [chats, hydrated, authUser]);

  useEffect(() => {
    if (!hydrated || !authUser) return;
    saveCustomSubjects(customSubjects, authUser.user_id);
  }, [customSubjects, hydrated, authUser]);

  useEffect(() => {
    if (!hydrated || !authUser) return;
    savePinnedSubjects(pinnedSubjects, authUser.user_id);
  }, [pinnedSubjects, hydrated, authUser]);

  useEffect(() => {
    if (!hydrated || !authUser) return;
    saveSavedCitations(savedCitations, authUser.user_id);
  }, [savedCitations, hydrated, authUser]);

  const allSubjects = useMemo(() => {
    const set = new Set<string>(customSubjects);
    for (const d of documents) {
      set.add(d.subject);
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [documents, customSubjects]);

  const activeChat = useMemo(
    () => chats.find((c) => c.id === activeChatId) || null,
    [chats, activeChatId]
  );

  const handleAuthenticated = async (
    session: AuthSessionResponse,
    rememberMe: boolean
  ) => {
    saveAuthSession(session.access_token, session.user, rememberMe);
    resetUserState();
    setAuthUser(session.user);
    setActiveView("dashboard");
    await loadUserScopedWorkspace(session.user);
  };

  const handleLogout = async () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      setIsStreaming(false);
    }
    await apiLogout();
    clearAuthSession();
    setAuthUser(null);
    resetUserState();
    setMobileSidebarOpen(false);
  };

  const handleUpdatePreferences = (patch: Partial<UserPreferences>) => {
    setPreferences((prev) => ({ ...prev, ...patch }));
  };

  const handleSelectSubject = useCallback(
    (nextSubject: string | null) => {
      setActiveSubject(nextSubject);
      if (activeChat && activeChat.subject !== nextSubject) {
        setActiveChatId(null);
      }
      if (nextSubject) {
        setAttachedDocs((prev) =>
          prev.filter((doc) => doc.subject === nextSubject)
        );
      }
    },
    [activeChat]
  );

  const handleNewChat = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      setIsStreaming(false);
    }
    setActiveChatId(null);
    setActiveView("chat");
    setActiveModal(null);
  };

  const handleSelectChat = (chatId: string) => {
    setActiveChatId(chatId);
    setActiveView("chat");
    setActiveModal(null);
    const chosen = chats.find((c) => c.id === chatId);
    if (chosen) {
      setActiveSubject(chosen.subject);
    }
  };

  const handleDeleteChat = (chatId: string) => {
    setChats((prev) => prev.filter((c) => c.id !== chatId));
    if (activeChatId === chatId) {
      setActiveChatId(null);
    }
    void deleteConversationApi(chatId)
      .then(() => fetchDashboard().then(setDashboard))
      .catch(() => undefined);
  };

  const handleTogglePinChat = (chatId: string) => {
    const existing = chats.find((c) => c.id === chatId);
    const nextPinned = !existing?.pinned;
    setChats((prev) =>
      prev.map((c) => (c.id === chatId ? { ...c, pinned: nextPinned } : c))
    );
    void patchConversation(chatId, { pinned: nextPinned }).catch(() => undefined);
  };

  const handleRenameChat = (chatId: string, nextTitle: string) => {
    setChats((prev) =>
      prev.map((c) => (c.id === chatId ? { ...c, title: nextTitle } : c))
    );
    void patchConversation(chatId, { title: nextTitle }).catch(() => undefined);
  };

  const handleShareChat = async (chatId: string) => {
    const chat = chats.find((c) => c.id === chatId);
    if (!chat) return;
    const lines: string[] = [
      `# ${chat.title}${chat.subject ? ` (${chat.subject})` : ""}`,
      "",
    ];
    for (const msg of chat.messages) {
      lines.push(
        msg.role === "user"
          ? `**User:** ${msg.content}`
          : `**Assistant:**\n${msg.content}`
      );
      if (msg.citations && msg.citations.length > 0) {
        lines.push(
          "Sources: " +
            msg.citations
              .map(
                (c) => `[${c.source_id}] ${c.file_name} (p. ${c.page_number})`
              )
              .join(", ")
        );
      }
      lines.push("");
    }
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      showToast("Copied conversation to clipboard", "info");
    } catch {
      showToast("Could not access clipboard", "error");
    }
  };

  const handleAddSubject = (subject: string) => {
    const clean = subject.trim();
    if (!clean) return;
    setCustomSubjects((prev) =>
      prev.includes(clean) ? prev : [...prev, clean]
    );
    handleSelectSubject(clean);
    void createSubjectFolder(clean)
      .then(() => refreshBackendData())
      .catch(() => undefined);
  };

  const handleTogglePinSubject = (subject: string) => {
    const nextPinned = !pinnedSubjects.includes(subject);
    setPinnedSubjects((prev) =>
      nextPinned ? [...prev, subject] : prev.filter((s) => s !== subject)
    );
    void createSubjectFolder(subject, nextPinned).catch(() => undefined);
  };

  const handleRenameSubject = async (oldSubject: string, newSubject: string) => {
    try {
      await renameSubject(oldSubject, newSubject);
      setCustomSubjects((prev) => {
        const filtered = prev.filter((s) => s !== oldSubject);
        return filtered.includes(newSubject)
          ? filtered
          : [...filtered, newSubject];
      });
      setPinnedSubjects((prev) =>
        prev.map((s) => (s === oldSubject ? newSubject : s))
      );
      if (activeSubject === oldSubject) {
        setActiveSubject(newSubject);
      }
      setChats((prev) =>
        prev.map((c) =>
          c.subject === oldSubject ? { ...c, subject: newSubject } : c
        )
      );
      if (activePdfTarget?.subject === oldSubject) {
        setActivePdfTarget({ ...activePdfTarget, subject: newSubject });
      }
      await refreshBackendData();
      showToast(`Renamed subject to ${newSubject}`, "success");
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to rename subject",
        "error"
      );
    }
  };

  const handleShareSubject = async (subject: string) => {
    const matchingDocs = documents.filter(
      (d) => d.subject.toLowerCase() === subject.toLowerCase()
    );
    const summaryContent =
      matchingDocs.length === 0
        ? `No documents indexed in **${subject}** yet.`
        : `### Indexed Study Materials in ${subject}\n\n` +
          matchingDocs
            .map((d) => `- **${d.file_name}** (${d.page_count} pages)`)
            .join("\n");
    const subjectChats = chats
      .filter((c) => (c.subject || "").toLowerCase() === subject.toLowerCase())
      .slice(0, 3);
    const shareMessages: ChatMessage[] = [
      {
        id: createId(),
        role: "assistant",
        content: summaryContent,
        created_at: new Date().toISOString(),
      },
      ...subjectChats.flatMap((c) => c.messages.slice(0, 4)),
    ];
    let shareUrl = "";
    try {
      const saved = await createShare({
        title: `${subject} — Study Subject`,
        subject,
        messages: shareMessages,
      });
      shareUrl = `${window.location.origin}${window.location.pathname}?share=${encodeURIComponent(saved.share_id)}`;
    } catch {
      shareUrl = `Subject: ${subject} (${matchingDocs.length} doc(s))`;
    }
    try {
      try { await navigator.clipboard.writeText(shareUrl); } catch { window.prompt("Copy share link:", shareUrl); }
      showToast(`Copied shareable link for ${subject}`, "success");
    } catch {
      showToast(`Share link ready: ${shareUrl}`, "info");
    }
  };

  const handleDeleteSubject = async (subject: string) => {
    const matchingDocs = documents.filter((d) => d.subject === subject);
    try {
      await deleteSubjectFolder(subject);
      const deletedSet = new Set(matchingDocs.map((d) => d.doc_id));
      setAttachedDocs((prev) => prev.filter((d) => !deletedSet.has(d.doc_id)));
      if (activePdfTarget && deletedSet.has(activePdfTarget.doc_id)) {
        setActivePdfTarget(null);
      }
      setCustomSubjects((prev) => prev.filter((s) => s !== subject));
      setPinnedSubjects((prev) => prev.filter((s) => s !== subject));
      if (activeSubject === subject) {
        setActiveSubject(null);
      }
      await refreshBackendData();
      showToast(
        matchingDocs.length > 0
          ? `Deleted ${subject} (${matchingDocs.length} doc${matchingDocs.length > 1 ? "s" : ""})`
          : `Removed subject ${subject}`,
        "success"
      );
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to delete subject",
        "error"
      );
    }
  };

  const handleUploadFiles = useCallback(
    async (files: FileList, requestedSubject: string, attachToChat = true) => {
      if (!authUser) return;
      const fileArray = Array.from(files);
      if (fileArray.length === 0) return;

      const effectiveSubject =
        (requestedSubject && requestedSubject.trim()) ||
        (activeSubject && activeSubject.trim()) ||
        "General";

      if (!customSubjects.includes(effectiveSubject)) {
        setCustomSubjects((prev) =>
          prev.includes(effectiveSubject) ? prev : [...prev, effectiveSubject]
        );
      }

      const queuedJobs: UploadJobStatus[] = [];
      const errors: string[] = [];

      await Promise.all(
        fileArray.map(async (file) => {
          try {
            const job = await enqueueUpload(file, effectiveSubject);
            queuedJobs.push(job);
          } catch (err) {
            errors.push(
              `${file.name}: ${err instanceof Error ? err.message : "Upload rejected"}`
            );
          }
        })
      );

      if (errors.length > 0 && queuedJobs.length === 0) {
        showToast(errors[0], "error");
        throw new Error(errors[0]);
      }

      if (queuedJobs.length > 0) {
        setUploadJobs((prev) => [...queuedJobs, ...prev].slice(0, 12));
        showToast(
          queuedJobs.length === 1
            ? `Processing ${queuedJobs[0].file_name} in background…`
            : `Queued ${queuedJobs.length} files for ${effectiveSubject}…`,
          "info"
        );
      }

      void Promise.all(
        queuedJobs.map(async (initialJob) => {
          let notifiedReady = false;
          const promoteReadyDoc = async (u: NonNullable<UploadJobStatus["result"]>, isFinal: boolean) => {
            await refreshBackendData();
            const docItem: DocumentItem = {
              doc_id: u.doc_id,
              file_name: u.file_name,
              subject: u.subject,
              page_count: u.page_count,
              scanned_pages: u.scanned_pages,
              ocr_pages: u.ocr_pages,
              warnings: u.warnings,
              created_at: new Date().toISOString(),
              ready_for_chat: u.ready_for_chat ?? true,
              indexed_vectors: isFinal ? true : (u.indexed_vectors ?? false),
            };
            setDocuments((prev) =>
              prev.some((d) => d.doc_id === docItem.doc_id)
                ? prev.map((d) => (d.doc_id === docItem.doc_id ? docItem : d))
                : [docItem, ...prev]
            );
            if (attachToChat) {
              setAttachedDocs((prev) =>
                prev.some((d) => d.doc_id === docItem.doc_id)
                  ? prev
                  : [...prev, docItem]
              );
            }
            if (!notifiedReady) {
              notifiedReady = true;
              if (attachToChat) {
                setActivePdfTarget({
                  doc_id: u.doc_id,
                  file_name: u.file_name,
                  page_number: 1,
                  subject: u.subject,
                });
                if (activeView === "chat") {
                  setIsPdfPanelOpen(true);
                }
              }
              showToast(
                isFinal
                  ? `Indexed ${u.file_name} (${u.page_count}p) → ${u.subject}`
                  : `Ready to chat: ${u.file_name} (${u.page_count}p) — vector indexing in background`,
                "success"
              );
            }
          };

          try {
            const finalJob = await watchUploadJob(
              initialJob.job_id,
              (updated) => {
                setUploadJobs((prev) =>
                  prev.map((item) =>
                    item.job_id === updated.job_id ? updated : item
                  )
                );
                if (
                  (updated.status === "ready_bm25" ||
                    updated.status === "ready_for_chat") &&
                  updated.result &&
                  !notifiedReady
                ) {
                  void promoteReadyDoc(updated.result, false);
                }
              }
            );

            if (finalJob.status === "completed" && finalJob.result) {
              await promoteReadyDoc(finalJob.result, true);
            } else if (finalJob.status === "completed") {
              await refreshBackendData();
            } else if (finalJob.status === "failed") {
              showToast(
                finalJob.error || `Failed to process ${finalJob.file_name}`,
                "error"
              );
            }
          } catch (err) {
            showToast(
              err instanceof Error
                ? err.message
                : `Upload failed for ${initialJob.file_name}`,
              "error"
            );
          }
        })
      );

      if (errors.length > 0) {
        showToast(errors[0], "error");
      }
    },
    [
      authUser,
      activeSubject,
      activeView,
      customSubjects,
      refreshBackendData,
      showToast,
    ]
  );

  // Full-screen window drag-and-drop overlay (only when logged in)
  useEffect(() => {
    if (!authUser) return;
    const hasFiles = (e: DragEvent) =>
      Array.from(e.dataTransfer?.types || []).includes("Files");

    const handleDragEnter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setIsDraggingFiles(true);
    };

    const handleDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = "copy";
      }
    };

    const handleDragLeave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0) {
        setIsDraggingFiles(false);
      }
    };

    const handleDrop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = 0;
      setIsDraggingFiles(false);
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void handleUploadFiles(
          e.dataTransfer.files,
          activeSubject || "General"
        );
      }
    };

    window.addEventListener("dragenter", handleDragEnter);
    window.addEventListener("dragover", handleDragOver);
    window.addEventListener("dragleave", handleDragLeave);
    window.addEventListener("drop", handleDrop);
    return () => {
      window.removeEventListener("dragenter", handleDragEnter);
      window.removeEventListener("dragover", handleDragOver);
      window.removeEventListener("dragleave", handleDragLeave);
      window.removeEventListener("drop", handleDrop);
    };
  }, [authUser, activeSubject, handleUploadFiles]);

  const handleDeleteDocument = async (docId: string) => {
    try {
      await deleteDocument(docId);
      setAttachedDocs((prev) => prev.filter((d) => d.doc_id !== docId));
      if (activePdfTarget?.doc_id === docId) {
        setActivePdfTarget(null);
      }
      await refreshBackendData();
      showToast("Document deleted", "success");
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to delete document",
        "error"
      );
    }
  };

  const handleOpenCitation = (cit: CitationItem) => {
    setActivePdfTarget({
      doc_id: cit.doc_id,
      file_name: cit.file_name,
      page_number: cit.page_number,
      subject: cit.subject,
      highlight_snippet: cit.snippet,
    });
    setIsPdfPanelOpen(true);
  };

  const handleToggleBookmark = (cit: CitationItem, query?: string) => {
    const key = `${cit.doc_id}:${cit.page_number}:${cit.child_id}`;
    const existing = savedCitations.find(
      (item) => `${item.doc_id}:${item.page_number}:${item.child_id}` === key
    );
    if (existing) {
      setSavedCitations((prev) => prev.filter((item) => item.id !== existing.id));
      void deleteSavedCitationFromBackend(existing.id).catch(() => undefined);
      showToast("Removed from Saved Citations", "info");
      return;
    }
    const next: SavedCitation = {
      ...cit,
      id: createId(),
      saved_at: new Date().toISOString(),
      query,
    };
    setSavedCitations((prev) => [next, ...prev]);
    void saveCitationToBackend(next).catch(() => undefined);
    showToast("Saved citation for quick revision", "success");
  };

  const sendPrompt = async (
    rawPrompt: string,
    studyModeOverride?: StudyMode,
    subjectOverride?: string | null
  ) => {
    const prompt = rawPrompt.trim();
    if (!prompt || isStreaming) return;

    setActiveView("chat");

    const scopedSubject =
      subjectOverride !== undefined ? subjectOverride : activeSubject;
    const useExistingThread =
      activeChat &&
      (subjectOverride === undefined || activeChat.subject === subjectOverride);

    const priorHistory: ChatHistoryItem[] = (
      useExistingThread ? activeChat.messages : []
    )
      .filter((m) => !m.error && !m.isStreaming && m.content.trim().length > 0)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const now = new Date().toISOString();
    const userMsg: ChatMessage = {
      id: createId(),
      role: "user",
      content: prompt,
      created_at: now,
    };
    const assistantMsgId = createId();
    const assistantPlaceholder: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      created_at: now,
      traces: [],
      citations: [],
      isStreaming: true,
    };

    const effectiveStudyMode = studyModeOverride || preferences.studyMode;
    let targetChatId = useExistingThread ? activeChatId : null;
    const threadSubject = useExistingThread ? activeChat!.subject : scopedSubject;

    if (!targetChatId) {
      targetChatId = createId();
      const title =
        prompt.length > 44 ? `${prompt.slice(0, 41)}…` : prompt;
      const newThread: ChatThread = {
        id: targetChatId,
        title,
        subject: scopedSubject,
        created_at: now,
        updated_at: now,
        messages: [userMsg, assistantPlaceholder],
      };
      setChats((prev) => [newThread, ...prev]);
      setActiveChatId(targetChatId);
    } else {
      setChats((prev) =>
        prev.map((c) =>
          c.id === targetChatId
            ? {
                ...c,
                subject: c.subject ?? scopedSubject,
                updated_at: now,
                messages: [...c.messages, userMsg, assistantPlaceholder],
              }
            : c
        )
      );
    }

    if (rawPrompt === input) {
      setInput("");
    }
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const updateAssistant = (
      updater: (msg: ChatMessage) => ChatMessage
    ) => {
      setChats((prev) =>
        prev.map((chat) =>
          chat.id === targetChatId
            ? {
                ...chat,
                updated_at: new Date().toISOString(),
                messages: chat.messages.map((m) =>
                  m.id === assistantMsgId ? updater(m) : m
                ),
              }
            : chat
        )
      );
    };

    try {
      await streamChat(
        {
          message: prompt,
          history: priorHistory,
          conversation_id: targetChatId,
          subject: threadSubject ?? scopedSubject,
          attached_doc_ids:
            subjectOverride !== undefined
              ? []
              : attachedDocs.map((d) => d.doc_id),
          mode: preferences.offlineMode ? "offline" : "auto",
          provider: preferences.offlineMode ? "ollama" : preferences.provider,
          study_mode: effectiveStudyMode,
          strict_grounding: preferences.strictGrounding,
        },
        {
          onTrace: (trace) => {
            updateAssistant((m) => ({
              ...m,
              traces: [...(m.traces || []), trace],
            }));
          },
          onToken: (token) => {
            updateAssistant((m) => ({
              ...m,
              content: m.content + token,
            }));
          },
          onCitations: (citations) => {
            updateAssistant((m) => ({
              ...m,
              citations,
            }));
          },
          onDone: (payload) => {
            updateAssistant((m) => ({
              ...m,
              content: m.content || payload.answer || "",
              model: payload.model,
              retries: payload.retries,
              isStreaming: false,
            }));
            void fetchDashboard().then(setDashboard).catch(() => undefined);
          },
          onError: (detail) => {
            updateAssistant((m) => ({
              ...m,
              error: detail,
              isStreaming: false,
            }));
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        updateAssistant((m) => ({
          ...m,
          error:
            err instanceof Error
              ? err.message
              : "Failed to reach streaming backend.",
          isStreaming: false,
        }));
      } else {
        updateAssistant((m) => ({ ...m, isStreaming: false }));
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleSend = () => {
    void sendPrompt(input);
  };

  const handleSummarizeActiveDocs = (overrideSubject?: string) => {
    const subj = overrideSubject || activeSubject;
    if (overrideSubject) {
      handleSelectSubject(overrideSubject);
    }
    const scopeText =
      !overrideSubject && attachedDocs.length > 0
        ? attachedDocs.map((d) => d.file_name).join(", ")
        : subj
          ? `${subj} documents`
          : "all uploaded documents";
    void sendPrompt(
      `Summarize the active documents (${scopeText}) clearly with structured headings, key takeaways, important formulas/definitions, and page citations.`,
      undefined,
      overrideSubject
    );
  };

  const handleQuizActiveDocs = (overrideSubject?: string) => {
    const subj = overrideSubject || activeSubject;
    if (overrideSubject) {
      handleSelectSubject(overrideSubject);
    }
    const scopeText =
      !overrideSubject && attachedDocs.length > 0
        ? attachedDocs.map((d) => d.file_name).join(", ")
        : subj
          ? `${subj} documents`
          : "all uploaded documents";
    void recordStudyActivity({
      activity_type: "quiz",
      subject: subj || "General",
      topic: `${subj || "Study"} Mock Quiz`,
      score: 100,
    })
      .then(() => fetchDashboard().then(setDashboard))
      .catch(() => undefined);
    void sendPrompt(
      `Create a 5-question exam-style mock quiz from the active documents (${scopeText}), mixing conceptual and application questions, followed by a concise Answer Key with page citations.`,
      "exam",
      overrideSubject
    );
  };

  const handleFeedback = async (
    message: ChatMessage,
    prevUserQuery: string | undefined,
    rating: 1 | -1
  ) => {
    const cits = message.citations || [];
    const scores = cits
      .map((c) => c.rerank_score)
      .filter((s) => Number.isFinite(s))
      .map((s) => 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, s)))));
    const avgConf =
      scores.length > 0
        ? Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(3))
        : null;

    setChats((prev) =>
      prev.map((chat) =>
        chat.id === activeChatId
          ? {
              ...chat,
              messages: chat.messages.map((m) =>
                m.id === message.id ? { ...m, rating } : m
              ),
            }
          : chat
      )
    );

    try {
      await submitFeedback({
        conversation_id: activeChatId,
        message_id: message.id,
        query: prevUserQuery || activeChat?.title || "Study Query",
        retrieved_chunks: cits.map((c) => ({
          doc_id: c.doc_id,
          file_name: c.file_name,
          page_number: c.page_number,
          snippet: c.snippet,
          rerank_score: c.rerank_score,
        })),
        answer: message.content,
        rating,
        citation_confidence: avgConf,
        grounded: cits.length > 0,
      });
      showToast(
        rating === 1
          ? "Thanks! Positive feedback logged."
          : "Feedback logged for quality improvement.",
        "info"
      );
      const dash = await fetchDashboard();
      setDashboard(dash);
    } catch {
      showToast("Could not save feedback right now.", "error");
    }
  };

  const handleRateFlashcard = (
    card: FlashcardItem,
    status: "got_it" | "review_again"
  ) => {
    const subj =
      (flashcardSubject && flashcardSubject !== "all"
        ? flashcardSubject
        : activeSubject) || "General";
    void recordStudyActivity({
      activity_type:
        status === "got_it" ? "flashcard_got_it" : "flashcard_review_again",
      subject: subj,
      topic: card.front.slice(0, 90),
      metadata: {
        doc_id: card.doc_id,
        file_name: card.file_name,
        page_number: card.page_number,
      },
    })
      .then(() => fetchDashboard().then(setDashboard))
      .catch(() => undefined);
  };

  const handleExportPdf = () => {
    if (!activeChat || activeChat.messages.length === 0) return;
    if (typeof window !== "undefined") {
      window.print();
    }
  };

  const handleExportMarkdown = () => {
    if (!activeChat || activeChat.messages.length === 0) return;
    const lines: string[] = [
      `# ${activeChat.title}`,
      activeChat.subject ? `**Subject:** ${activeChat.subject}` : "",
      "",
    ];
    for (const msg of activeChat.messages) {
      if (msg.role === "user") {
        lines.push(`## User\n\n${msg.content}\n`);
      } else {
        lines.push(`## Assistant\n\n${msg.content}\n`);
        if (msg.citations && msg.citations.length > 0) {
          lines.push(
            "**Sources:** " +
              msg.citations
                .map(
                  (c) =>
                    `[${c.source_id}] ${c.file_name} · p. ${c.page_number}`
                )
                .join(" | ") +
              "\n"
          );
        }
      }
    }
    downloadBlob(
      `${slugifyTitle(activeChat.title)}.md`,
      lines.filter(Boolean).join("\n"),
      "text/markdown;charset=utf-8"
    );
    showToast("Exported Markdown study notes", "success");
  };

  const handleExportAnki = () => {
    if (!activeChat || activeChat.messages.length === 0) return;
    const rows: string[] = [];
    const tag = slugifyTitle(activeChat.subject || "studyrag");
    const msgs = activeChat.messages;
    for (let i = 0; i < msgs.length - 1; i++) {
      if (msgs[i].role === "user" && msgs[i + 1].role === "assistant") {
        const front = msgs[i].content.replace(/\s+/g, " ").trim();
        const citNote =
          msgs[i + 1].citations && msgs[i + 1].citations!.length > 0
            ? ` (Sources: ${msgs[i + 1]
                .citations!.slice(0, 4)
                .map((c) => `${c.file_name} p.${c.page_number}`)
                .join(", ")})`
            : "";
        const back = `${msgs[i + 1].content.replace(/\t/g, " ").replace(/\r?\n+/g, "<br>")}${citNote}`;
        if (front && back) {
          rows.push(`${front}\t${back}\t${tag}`);
        }
      }
    }
    if (rows.length === 0) {
      showToast("No Q&A pairs available for Anki export", "error");
      return;
    }
    downloadBlob(
      `${slugifyTitle(activeChat.title)}-anki.tsv`,
      rows.join("\n"),
      "text/tab-separated-values;charset=utf-8"
    );
    showToast(`Exported ${rows.length} Anki card(s) (.tsv)`, "success");
  };

  const handleCreateShareLink = async () => {
    if (!activeChat || activeChat.messages.length === 0) return;
    const cleanMessages = activeChat.messages.map((m) => ({
      id: m.id,
      role: m.role,
      content: m.content,
      created_at: m.created_at,
      citations: m.citations || [],
      model: m.model || null,
    }));

    let shareUrl = "";
    try {
      const saved = await createShare({
        title: activeChat.title,
        subject: activeChat.subject,
        messages: cleanMessages,
      });
      shareUrl = `${window.location.origin}${window.location.pathname}?share=${encodeURIComponent(saved.share_id)}`;
    } catch {
      const compactPayload = {
        share_id: "local",
        title: activeChat.title,
        subject: activeChat.subject,
        messages: cleanMessages.slice(-10),
        created_at: new Date().toISOString(),
      };
      const encoded = btoa(
        unescape(encodeURIComponent(JSON.stringify(compactPayload)))
      );
      shareUrl = `${window.location.origin}${window.location.pathname}#share=${encoded}`;
    }

    try {
      try { await navigator.clipboard.writeText(shareUrl); } catch { window.prompt("Copy share link:", shareUrl); }
      showToast("Read-only share link copied to clipboard", "success");
    } catch {
      showToast(`Share URL ready: ${shareUrl}`, "info");
    }
  };

  const handleStop = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsStreaming(false);
  };

  const runGenerateFlashcards = async (override?: {
    subject?: string;
    topic?: string;
    docIds?: string[];
    count?: number;
  }) => {
    const subjRaw =
      override?.subject !== undefined ? override.subject : flashcardSubject;
    const topicVal =
      override?.topic !== undefined ? override.topic : flashcardTopic;
    const docIdsVal =
      override?.docIds !== undefined ? override.docIds : flashcardDocIds;
    const countVal =
      override?.count !== undefined ? override.count : flashcardCount;

    setFlashcardGenerating(true);
    setFlashcardError(null);
    try {
      const res = await generateFlashcards({
        subject: subjRaw && subjRaw !== "all" ? subjRaw : null,
        doc_ids: docIdsVal.length > 0 ? docIdsVal : undefined,
        topic: topicVal.trim() || null,
        count: countVal,
        mode: preferences.offlineMode ? "offline" : "auto",
        provider: preferences.offlineMode ? "ollama" : preferences.provider,
      });
      setFlashcardCards(res.cards);
      setFlashcardLinks(res.topic_links);
    } catch (err) {
      setFlashcardError(
        err instanceof Error ? err.message : "Failed to generate flashcards."
      );
    } finally {
      setFlashcardGenerating(false);
    }
  };

  const handleMakeFlashcards = (
    topic?: string,
    citations?: CitationItem[],
    subjectOverride?: string
  ) => {
    const cleanTopic = (topic || "").trim().slice(0, 140);
    const derivedSubject =
      subjectOverride ||
      activeSubject ||
      (citations && citations[0]
        ? documents.find((d) => d.doc_id === citations[0].doc_id)?.subject
        : undefined) ||
      "all";
    const derivedDocIds =
      citations && citations.length > 0
        ? Array.from(new Set(citations.map((c) => c.doc_id).filter(Boolean)))
        : subjectOverride
          ? []
          : attachedDocs.map((d) => d.doc_id);

    setFlashcardSubject(derivedSubject);
    setFlashcardTopic(cleanTopic);
    setFlashcardDocIds(derivedDocIds);
    setStudioTab("flashcards");
    setActiveView("flashcards");

    void runGenerateFlashcards({
      subject: derivedSubject,
      topic: cleanTopic,
      docIds: derivedDocIds,
      count: flashcardCount,
    });
  };

  if (authChecking) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-[var(--bg-canvas)] text-[var(--text-muted)]">
        <div className="flex items-center gap-2.5 text-sm">
          <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-blue)]" />
          <span>Loading your study workspace…</span>
        </div>
      </div>
    );
  }

  if (!authUser) {
    return (
      <>
        <LoginView
          theme={preferences.theme}
          onToggleTheme={() =>
            handleUpdatePreferences({
              theme: preferences.theme === "dark" ? "light" : "dark",
            })
          }
          onAuthenticated={(session, rememberMe) =>
            void handleAuthenticated(session, rememberMe)
          }
        />

        {sharedView && (
          <SharedConversationModal
            sharedView={sharedView}
            theme={preferences.theme}
            onClose={() => setSharedView(null)}
            onOpenCitation={handleOpenCitation}
          />
        )}
      </>
    );
  }

  return (
    <>
      <div className="no-print flex h-dvh w-full max-w-full overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
        <Sidebar
          user={authUser}
          onLogout={() => void handleLogout()}
          collapsed={sidebarCollapsed}
          onCollapse={() => setSidebarCollapsed(true)}
          mobileOpen={mobileSidebarOpen}
          onCloseMobile={() => setMobileSidebarOpen(false)}
          activeView={activeView}
          onSelectView={(view) => {
            setActiveView(view);
            if (view === "flashcards") {
              setFlashcardDocIds(attachedDocs.map((d) => d.doc_id));
              if (activeSubject) {
                setFlashcardSubject(activeSubject);
              }
            } else if (view === "dashboard") {
              void fetchDashboard().then(setDashboard).catch(() => undefined);
            }
          }}
          chats={chats}
          activeChatId={activeChatId}
          onSelectChat={(id) => {
            handleSelectChat(id);
            setMobileSidebarOpen(false);
          }}
          onNewChat={handleNewChat}
          onDeleteChat={handleDeleteChat}
          onTogglePinChat={handleTogglePinChat}
          onRenameChat={handleRenameChat}
          onShareChat={(id) => void handleShareChat(id)}
          documents={documents}
          customSubjects={customSubjects}
          pinnedSubjects={pinnedSubjects}
          activeSubject={activeSubject}
          onSelectSubject={(subj) => {
            handleSelectSubject(subj);
            setMobileSidebarOpen(false);
          }}
          onAddSubject={handleAddSubject}
          onTogglePinSubject={handleTogglePinSubject}
          onRenameSubject={handleRenameSubject}
          onShareSubject={(subj) => void handleShareSubject(subj)}
          onDeleteSubject={handleDeleteSubject}
          savedCitationsCount={savedCitations.length}
          activeModal={activeModal}
          onOpenModal={setActiveModal}
          preferences={preferences}
          health={health}
        />

        {activeView === "dashboard" ? (
          <DashboardView
            user={authUser}
            dashboard={dashboard}
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            onOpenMobileDrawer={() => setMobileSidebarOpen(true)}
            activeSubject={activeSubject}
            onStartStudying={(subj) => {
              if (subj !== undefined) {
                handleSelectSubject(subj);
              }
              setActiveChatId(null);
              setActiveView("chat");
            }}
            onUploadFiles={(files, subj) => handleUploadFiles(files, subj, false)}
            onSummarizeSubject={(subj) => handleSummarizeActiveDocs(subj)}
            onQuizSubject={(subj) => {
              setFlashcardSubject(subj);
              setStudioTab("quiz");
              setActiveView("flashcards");
            }}
            onFlashcardsSubject={(subj, topic) => {
              setStudioTab("flashcards");
              handleMakeFlashcards(topic, undefined, subj);
            }}
          />
        ) : activeView === "flashcards" ? (
          <FlashcardsView
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            onOpenMobileDrawer={() => setMobileSidebarOpen(true)}
            subjects={allSubjects}
            documents={documents}
            activeSubject={activeSubject}
            cards={flashcardCards}
            topicLinks={flashcardLinks}
            isGenerating={flashcardGenerating}
            error={flashcardError}
            selectedSubject={flashcardSubject}
            topicInput={flashcardTopic}
            cardCount={flashcardCount}
            lowPower3D={preferences.lowPower3D}
            llmMode={preferences.offlineMode ? "offline" : "auto"}
            provider={preferences.offlineMode ? "ollama" : preferences.provider}
            studioTab={studioTab}
            onStudioTabChange={setStudioTab}
            onSelectedSubjectChange={(subj) => {
              setFlashcardSubject(subj);
              setFlashcardDocIds([]);
            }}
            onTopicInputChange={setFlashcardTopic}
            onCardCountChange={setFlashcardCount}
            onGenerate={() => void runGenerateFlashcards()}
            onBackToChat={() => setActiveView("chat")}
            onOpenPdfTarget={(target) => {
              setActivePdfTarget(target);
              setIsPdfPanelOpen(true);
            }}
            onRateCard={handleRateFlashcard}
            onActivityUpdated={() =>
              void fetchDashboard().then(setDashboard).catch(() => undefined)
            }
          />
        ) : (
          <ChatWorkspace
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            onOpenMobileDrawer={() => setMobileSidebarOpen(true)}
            messages={activeChat?.messages || []}
            input={input}
            onInputChange={setInput}
            onSend={handleSend}
            onStop={handleStop}
            isStreaming={isStreaming}
            subjects={allSubjects}
            activeSubject={activeSubject}
            onSelectSubject={handleSelectSubject}
            documents={documents}
            preferences={preferences}
            onUpdatePreferences={handleUpdatePreferences}
            isPdfPanelOpen={isPdfPanelOpen}
            onTogglePdfPanel={() => setIsPdfPanelOpen((prev) => !prev)}
            onQuickUploadFiles={handleUploadFiles}
            onSummarizeActiveDocs={() => handleSummarizeActiveDocs()}
            onQuizActiveDocs={() => handleQuizActiveDocs()}
            onExportPdf={handleExportPdf}
            onExportMarkdown={handleExportMarkdown}
            onExportAnki={handleExportAnki}
            onCreateShareLink={handleCreateShareLink}
            uploadJobs={uploadJobs}
            attachedDocs={attachedDocs}
            onAttachLibraryDoc={(doc) => {
              setAttachedDocs((prev) =>
                prev.some((d) => d.doc_id === doc.doc_id) ? prev : [...prev, doc]
              );
              if (doc.subject && !activeSubject) {
                setActiveSubject(doc.subject);
              }
              showToast(`Attached ${doc.file_name} from Library`, "success");
            }}
            onOpenAttachedDoc={(doc) => {
              setActivePdfTarget({
                doc_id: doc.doc_id,
                file_name: doc.file_name,
                page_number: 1,
                subject: doc.subject,
              });
              setIsPdfPanelOpen(true);
            }}
            onRemoveAttachedDoc={(docId) =>
              setAttachedDocs((prev) => prev.filter((d) => d.doc_id !== docId))
            }
            onOpenLibrary={() => setActiveModal("library")}
            onOpenCitation={handleOpenCitation}
            savedCitations={savedCitations}
            onToggleBookmark={handleToggleBookmark}
            onMakeFlashcards={(topic, cits) =>
              handleMakeFlashcards(topic, cits)
            }
            onFeedback={(msg, prevQuery, rating) =>
              void handleFeedback(msg, prevQuery, rating)
            }
            toast={toast}
          />
        )}

        {isPdfPanelOpen && (
          <PdfArtifactPanel
            target={activePdfTarget}
            documents={documents}
            activeSubject={activeSubject}
            onSelectDocument={setActivePdfTarget}
            onClose={() => setIsPdfPanelOpen(false)}
          />
        )}

        <WorkspaceModals
          activeModal={activeModal}
          onClose={() => setActiveModal(null)}
          documents={documents}
          subjects={allSubjects}
          activeSubject={activeSubject}
          onUploadFiles={handleUploadFiles}
          onDeleteDocument={handleDeleteDocument}
          onOpenPdfTarget={(target) => {
            setActivePdfTarget(target);
            setIsPdfPanelOpen(true);
          }}
          savedCitations={savedCitations}
          onRemoveSavedCitation={(id) =>
            setSavedCitations((prev) => prev.filter((item) => item.id !== id))
          }
          preferences={preferences}
          onUpdatePreferences={handleUpdatePreferences}
          health={health}
          onRefreshHealth={refreshBackendData}
        />

        {/* Full-Screen Drag-and-Drop Overlay */}
        {isDraggingFiles && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center backdrop-blur-md p-6 pointer-events-none"
            style={{ backgroundColor: "var(--overlay-backdrop)" }}
          >
            <div
              className="flex flex-col items-center justify-center rounded-3xl border-2 border-dashed px-8 sm:px-12 py-10 text-center shadow-2xl"
              style={{
                backgroundColor: "var(--overlay-card-bg)",
                borderColor: "var(--overlay-card-border)",
              }}
            >
              <div className="mb-5 flex items-center gap-4">
                <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#3B82F6]/15 text-[#3B82F6]">
                  <ImageIcon className="h-6 w-6" />
                </span>
                <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#3B82F6]/20 text-[#3B82F6]">
                  <FileText className="h-7 w-7" />
                </span>
                <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#3B82F6]/15 text-[#3B82F6]">
                  <FolderUp className="h-6 w-6" />
                </span>
              </div>
              <p className="font-serif-display text-2xl font-normal text-[var(--text-primary)]">
                Drop files here
              </p>
              <p className="mt-2 text-xs text-[var(--text-muted)]">
                Uploading to{" "}
                <span className="font-medium text-[#3B82F6]">
                  {activeSubject || "General"}
                </span>{" "}
                · PDF, PPTX, DOCX, TXT, MD, Images
              </p>
            </div>
          </div>
        )}

        {sharedView && (
          <SharedConversationModal
            sharedView={sharedView}
            theme={preferences.theme}
            onClose={() => setSharedView(null)}
            onOpenCitation={handleOpenCitation}
          />
        )}
      </div>

      {/* Printable PDF Export Container (visible only during window.print()) */}
      {activeChat && (
        <section className="print-only-export">
          <header className="mb-6 border-b border-gray-300 pb-4">
            <h1 className="font-serif-display text-2xl text-gray-900">
              {activeChat.title}
            </h1>
            <p className="mt-1 text-xs text-gray-600">
              StudyRAG Export
              {activeChat.subject ? ` · Subject: ${activeChat.subject}` : ""} ·{" "}
              {new Date().toLocaleDateString()}
            </p>
          </header>

          <div className="space-y-6">
            {activeChat.messages.map((msg) => (
              <div key={`print-${msg.id}`} className="print-message">
                {msg.role === "user" ? (
                  <div className="mb-2 rounded-xl border border-gray-300 bg-gray-100 px-4 py-2.5 text-sm font-medium text-gray-900">
                    {msg.content}
                  </div>
                ) : (
                  <div>
                    <MarkdownMessage
                      content={msg.content}
                      citations={msg.citations}
                      theme="light"
                    />
                    {msg.citations && msg.citations.length > 0 && (
                      <div className="mt-2 border-t border-gray-200 pt-1.5 text-[10pt] text-gray-600">
                        Sources:{" "}
                        {msg.citations
                          .map(
                            (c) =>
                              `[${c.source_id}] ${c.file_name} · p. ${c.page_number}`
                          )
                          .join(" | ")}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}
    </>
  );
}

function SharedConversationModal({
  sharedView,
  theme,
  onClose,
  onOpenCitation,
}: {
  sharedView: SharePayload;
  theme: "dark" | "light";
  onClose: () => void;
  onOpenCitation: (cit: CitationItem) => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4">
      <div className="flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-3.5">
          <div>
            <h2 className="font-serif-display text-xl font-normal text-[var(--text-primary)]">
              {sharedView.title}
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Read-only shared study thread
              {sharedView.subject ? ` · ${sharedView.subject}` : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {sharedView.messages.map((msg, idx) =>
            msg.role === "user" ? (
              <div key={msg.id || idx} className="flex justify-end">
                <div className="max-w-[85%] rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-2.5 text-sm text-[var(--text-primary)]">
                  {msg.content}
                </div>
              </div>
            ) : (
              <div key={msg.id || idx}>
                <MarkdownMessage
                  content={msg.content}
                  citations={msg.citations}
                  theme={theme}
                  onCitationClick={onOpenCitation}
                />
              </div>
            )
          )}
        </div>
      </div>
    </div>
  );
}
