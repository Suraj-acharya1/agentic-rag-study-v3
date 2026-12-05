"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  Filter,
  FolderOpen,
  Layers,
  LayoutDashboard,
  LogOut,
  MessageSquarePlus,
  MoreVertical,
  PanelLeftClose,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  SearchCode,
  Settings,
  Share2,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type {
  AuthUser,
  ChatThread,
  DocumentItem,
  HealthResponse,
  UserPreferences,
} from "@/types/rag";

export type WorkspaceModalKind =
  | null
  | "library"
  | "inspector"
  | "citations"
  | "customize"
  | "settings";


type ContextMenuState =
  | { kind: "subject"; key: string; x: number; y: number }
  | { kind: "chat"; key: string; x: number; y: number }
  | null;

interface SidebarProps {
  user: AuthUser;
  onLogout: () => void;
  collapsed: boolean;
  onCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  chats: ChatThread[];
  activeChatId: string | null;
  onSelectChat: (chatId: string) => void;
  onNewChat: () => void;
  onDeleteChat: (chatId: string) => void;
  onTogglePinChat: (chatId: string) => void;
  onRenameChat: (chatId: string, nextTitle: string) => void;
  onShareChat: (chatId: string) => void;
  documents: DocumentItem[];
  customSubjects: string[];
  pinnedSubjects: string[];
  activeSubject: string | null;
  onSelectSubject: (subject: string | null) => void;
  onAddSubject: (subject: string) => void;
  onTogglePinSubject: (subject: string) => void;
  onRenameSubject: (oldSubject: string, newSubject: string) => Promise<void>;
  onShareSubject: (subject: string) => void;
  onDeleteSubject: (subject: string) => Promise<void>;
  savedCitationsCount: number;
  activeView: "dashboard" | "chat" | "flashcards";
  onSelectView: (view: "dashboard" | "chat" | "flashcards") => void;
  activeModal: WorkspaceModalKind;
  onOpenModal: (modal: WorkspaceModalKind) => void;
  preferences: UserPreferences;
  health: HealthResponse | null;
}

export function Sidebar({
  user,
  onLogout,
  collapsed,
  onCollapse,
  mobileOpen,
  onCloseMobile,
  chats,
  activeChatId,
  onSelectChat,
  onNewChat,
  onDeleteChat,
  onTogglePinChat,
  onRenameChat,
  onShareChat,
  documents,
  customSubjects,
  pinnedSubjects,
  activeSubject,
  onSelectSubject,
  onAddSubject,
  onTogglePinSubject,
  onRenameSubject,
  onShareSubject,
  onDeleteSubject,
  savedCitationsCount,
  activeView,
  onSelectView,
  activeModal,
  onOpenModal,
  preferences,
  health,
}: SidebarProps) {
  const [showChatSearch, setShowChatSearch] = useState(false);
  const [chatFilter, setChatFilter] = useState("");
  const [addingSubject, setAddingSubject] = useState(false);
  const [newSubjectName, setNewSubjectName] = useState("");
  const [contextMenu, setContextMenu] = useState<ContextMenuState>(null);
  const [editingItem, setEditingItem] = useState<{
    kind: "subject" | "chat";
    key: string;
  } | null>(null);
  const [editingValue, setEditingValue] = useState("");

  const menuRef = useRef<HTMLDivElement>(null);
  const touchStartX = useRef<number | null>(null);

  useEffect(() => {
    if (!contextMenu) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setContextMenu(null);
      }
    };
    const handleMouseDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setContextMenu(null);
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handleMouseDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handleMouseDown);
    };
  }, [contextMenu]);

  const pinnedSubjectSet = useMemo(
    () => new Set(pinnedSubjects),
    [pinnedSubjects]
  );

  const subjectCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const subj of customSubjects) {
      counts.set(subj, counts.get(subj) || 0);
    }
    for (const doc of documents) {
      counts.set(doc.subject, (counts.get(doc.subject) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => {
      const aPinned = pinnedSubjectSet.has(a[0]);
      const bPinned = pinnedSubjectSet.has(b[0]);
      if (aPinned !== bPinned) return aPinned ? -1 : 1;
      return a[0].localeCompare(b[0]);
    });
  }, [documents, customSubjects, pinnedSubjectSet]);

  const filteredChats = useMemo(() => {
    const q = chatFilter.trim().toLowerCase();
    return chats
      .filter((chat) => {
        if (!q) return true;
        return (
          chat.title.toLowerCase().includes(q) ||
          (chat.subject && chat.subject.toLowerCase().includes(q))
        );
      })
      .sort((a, b) => {
        const aPinned = Boolean(a.pinned);
        const bPinned = Boolean(b.pinned);
        if (aPinned !== bPinned) return aPinned ? -1 : 1;
        return (b.updated_at || "").localeCompare(a.updated_at || "");
      });
  }, [chats, chatFilter]);

  const openMenuAt = (
    kind: "subject" | "chat",
    key: string,
    clientX: number,
    clientY: number
  ) => {
    const menuWidth = 196;
    const menuHeight = 180;
    const x =
      typeof window !== "undefined"
        ? Math.min(clientX, window.innerWidth - menuWidth - 12)
        : clientX;
    const y =
      typeof window !== "undefined"
        ? Math.min(clientY, window.innerHeight - menuHeight - 12)
        : clientY;
    setContextMenu({ kind, key, x: Math.max(8, x), y: Math.max(8, y) });
  };

  const handleCreateSubject = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newSubjectName.trim();
    if (!cleaned) return;
    onAddSubject(cleaned);
    setNewSubjectName("");
    setAddingSubject(false);
  };

  const commitRename = async () => {
    if (!editingItem) return;
    const trimmed = editingValue.trim();
    const target = editingItem;
    setEditingItem(null);
    if (!trimmed || trimmed === target.key) return;

    if (target.kind === "subject") {
      await onRenameSubject(target.key, trimmed);
    } else {
      const existing = chats.find((c) => c.id === target.key);
      if (existing && trimmed !== existing.title) {
        onRenameChat(target.key, trimmed);
      }
    }
  };

  const isOffline = preferences.offlineMode || preferences.provider === "ollama";
  const connectionLabel = isOffline
    ? "Offline · Ollama"
    : health?.providers.groq_configured || health?.providers.gemini_configured
      ? "Online · Groq/Gemini"
      : health
        ? "Online · Ready"
        : "Backend · Checking";

  const contextSubjectPinned =
    contextMenu?.kind === "subject" && pinnedSubjectSet.has(contextMenu.key);
  const contextChat =
    contextMenu?.kind === "chat"
      ? chats.find((c) => c.id === contextMenu.key) || null
      : null;

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          aria-hidden="true"
          className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[1px] md:hidden"
        />
      )}
      <aside
        onTouchStart={(e) => {
          touchStartX.current = e.touches[0]?.clientX ?? null;
        }}
        onTouchEnd={(e) => {
          if (touchStartX.current === null) return;
          const endX = e.changedTouches[0]?.clientX ?? touchStartX.current;
          if (touchStartX.current - endX > 60) {
            onCloseMobile();
          }
          touchStartX.current = null;
        }}
        className={`fixed inset-y-0 left-0 z-50 flex h-full w-[280px] max-w-[85vw] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)] select-none transition-transform duration-250 ease-out md:static md:w-[260px] md:max-w-none md:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        } ${collapsed ? "md:hidden" : "md:flex"}`}
      >
      {/* Top Bar */}
      <div className="flex items-center justify-between px-3.5 pt-3.5 pb-2">
        <button
          type="button"
          onClick={() => {
            onSelectView("dashboard");
            onCloseMobile();
          }}
          className="flex items-center gap-2 text-sm font-semibold tracking-tight text-[var(--text-primary)] cursor-pointer"
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-[var(--accent-blue)]/15 text-[var(--accent-blue)]">
            <Sparkles className="h-3.5 w-3.5" />
          </span>
          <span>StudyRAG</span>
        </button>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setShowChatSearch((prev) => !prev)}
            title="Search chats"
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <Search className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onCollapse}
            title="Collapse sidebar"
            className="hidden md:inline-flex rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <PanelLeftClose className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] md:hidden cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Primary Nav */}
      <nav className="space-y-0.5 px-2.5 py-1.5">
        <SidebarNavButton
          icon={<LayoutDashboard className="h-4 w-4" />}
          label="Dashboard"
          active={activeView === "dashboard" && activeModal === null}
          onClick={() => {
            onSelectView("dashboard");
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<MessageSquarePlus className="h-4 w-4" />}
          label="New chat"
          active={activeView === "chat" && activeModal === null && activeChatId === null}
          onClick={() => {
            onNewChat();
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<Layers className="h-4 w-4" />}
          label="Flashcards"
          active={activeView === "flashcards" && activeModal === null}
          onClick={() => {
            onSelectView("flashcards");
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<FolderOpen className="h-4 w-4" />}
          label="PDF Library"
          badge={documents.length > 0 ? String(documents.length) : undefined}
          active={activeModal === "library"}
          onClick={() => {
            onOpenModal("library");
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<SearchCode className="h-4 w-4" />}
          label="Search Inspector"
          active={activeModal === "inspector"}
          onClick={() => {
            onOpenModal("inspector");
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<Bookmark className="h-4 w-4" />}
          label="Saved Citations"
          badge={savedCitationsCount > 0 ? String(savedCitationsCount) : undefined}
          active={activeModal === "citations"}
          onClick={() => {
            onOpenModal("citations");
            onCloseMobile();
          }}
        />
        <SidebarNavButton
          icon={<SlidersHorizontal className="h-4 w-4" />}
          label="Customize"
          active={activeModal === "customize"}
          onClick={() => {
            onOpenModal("customize");
            onCloseMobile();
          }}
        />
      </nav>

      {/* Scrollable Subjects & Recent Chats */}
      <div
        className="flex-1 overflow-y-auto px-2.5 pt-3 pb-2 space-y-5"
        onScroll={() => {
          if (contextMenu) setContextMenu(null);
        }}
      >
        {/* Subjects (Notebooks) */}
        <div>
          <div className="flex items-center justify-between px-2 pb-1.5">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Subjects
            </span>
            <button
              type="button"
              onClick={() => setAddingSubject((prev) => !prev)}
              className="inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[11px] font-medium text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <Plus className="h-3 w-3" />
              <span>New subject</span>
            </button>
          </div>

          {addingSubject && (
            <form onSubmit={handleCreateSubject} className="mb-2 px-1">
              <input
                type="text"
                autoFocus
                value={newSubjectName}
                onChange={(e) => setNewSubjectName(e.target.value)}
                placeholder="Subject (e.g. TOC, Unix)"
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
              />
            </form>
          )}

          {subjectCounts.length === 0 ? (
            <p className="px-2 py-1 text-xs text-[var(--text-muted)]/80">
              No subjects indexed yet
            </p>
          ) : (
            <div className="space-y-0.5">
              {subjectCounts.map(([subject, count]) => {
                const selected = activeSubject === subject;
                const isPinned = pinnedSubjectSet.has(subject);
                const isEditing =
                  editingItem?.kind === "subject" && editingItem.key === subject;
                const menuActive =
                  contextMenu?.kind === "subject" && contextMenu.key === subject;

                if (isEditing) {
                  return (
                    <form
                      key={subject}
                      onSubmit={(e) => {
                        e.preventDefault();
                        void commitRename();
                      }}
                      className="px-1 py-0.5"
                    >
                      <input
                        type="text"
                        autoFocus
                        value={editingValue}
                        onChange={(e) => setEditingValue(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") {
                            setEditingItem(null);
                          }
                        }}
                        onBlur={() => void commitRename()}
                        className="w-full rounded-lg border border-[#3B82F6] bg-[var(--bg-canvas)] px-2.5 py-1 text-xs text-[var(--text-primary)] focus:outline-none"
                      />
                    </form>
                  );
                }

                return (
                  <div
                    key={subject}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      openMenuAt("subject", subject, e.clientX, e.clientY);
                    }}
                    className={`group flex items-center justify-between rounded-xl px-2.5 py-1.5 text-xs transition-colors ${
                      selected
                        ? "bg-[var(--bg-surface-hover)] text-[var(--text-primary)] font-medium"
                        : "text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)]/70 hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() =>
                        onSelectSubject(selected ? null : subject)
                      }
                      className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                    >
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          selected ? "bg-[#3B82F6]" : "bg-[var(--border-subtle)]"
                        }`}
                      />
                      <span className="truncate">{subject}</span>
                      {isPinned && (
                        <Pin className="h-3 w-3 shrink-0 text-[#3B82F6]" />
                      )}
                    </button>

                    <div className="ml-1 flex items-center gap-1">
                      <span className="rounded-md bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
                        {count}
                      </span>
                      <button
                        type="button"
                        aria-label={`Subject actions for ${subject}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          const rect = e.currentTarget.getBoundingClientRect();
                          openMenuAt("subject", subject, rect.right, rect.bottom + 4);
                        }}
                        className={`rounded-md p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] transition-opacity cursor-pointer ${
                          menuActive
                            ? "opacity-100 text-[var(--text-primary)]"
                            : "opacity-0 group-hover:opacity-100"
                        }`}
                      >
                        <MoreVertical className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* All Recent Chats */}
        <div>
          <div className="flex items-center justify-between px-2 pb-1.5">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              All
            </span>
            <button
              type="button"
              onClick={() => setShowChatSearch((prev) => !prev)}
              title="Filter recent chats"
              className="rounded-md p-1 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <Filter className="h-3 w-3" />
            </button>
          </div>

          {showChatSearch && (
            <div className="mb-2 px-1">
              <input
                type="text"
                value={chatFilter}
                onChange={(e) => setChatFilter(e.target.value)}
                placeholder="Filter chats…"
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[#3B82F6] focus:outline-none"
              />
            </div>
          )}

          {filteredChats.length === 0 ? (
            <p className="px-2 py-1 text-xs text-[var(--text-muted)]/80">
              {chats.length === 0 ? "Recent chats appear here" : "No matching chats"}
            </p>
          ) : (
            <div className="space-y-0.5">
              {filteredChats.map((chat) => {
                const isActive = chat.id === activeChatId;
                const isEditing =
                  editingItem?.kind === "chat" && editingItem.key === chat.id;
                const menuActive =
                  contextMenu?.kind === "chat" && contextMenu.key === chat.id;

                if (isEditing) {
                  return (
                    <form
                      key={chat.id}
                      onSubmit={(e) => {
                        e.preventDefault();
                        void commitRename();
                      }}
                      className="px-1 py-0.5"
                    >
                      <input
                        type="text"
                        autoFocus
                        value={editingValue}
                        onChange={(e) => setEditingValue(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") {
                            setEditingItem(null);
                          }
                        }}
                        onBlur={() => void commitRename()}
                        className="w-full rounded-lg border border-[#3B82F6] bg-[var(--bg-canvas)] px-2.5 py-1 text-xs text-[var(--text-primary)] focus:outline-none"
                      />
                    </form>
                  );
                }

                return (
                  <div
                    key={chat.id}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      openMenuAt("chat", chat.id, e.clientX, e.clientY);
                    }}
                    className={`group flex items-center justify-between rounded-xl px-2.5 py-1.5 text-xs transition-colors ${
                      isActive
                        ? "bg-[var(--bg-surface-hover)] text-[var(--text-primary)] font-medium"
                        : "text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)]/70 hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectChat(chat.id)}
                      className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                    >
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          isActive ? "bg-[#3B82F6]" : "bg-transparent"
                        }`}
                      />
                      <span className="truncate">{chat.title}</span>
                      {chat.subject && (
                        <span className="shrink-0 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 py-0.2 text-[10px] text-[var(--text-muted)]">
                          {chat.subject}
                        </span>
                      )}
                      {chat.pinned && (
                        <Pin className="h-3 w-3 shrink-0 text-[var(--accent-blue)]" />
                      )}
                    </button>
                    <button
                      type="button"
                      aria-label={`Chat actions for ${chat.title}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        const rect = e.currentTarget.getBoundingClientRect();
                        openMenuAt("chat", chat.id, rect.right, rect.bottom + 4);
                      }}
                      className={`ml-1 rounded-md p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] transition-opacity cursor-pointer ${
                        menuActive
                          ? "opacity-100 text-[var(--text-primary)]"
                          : "opacity-0 group-hover:opacity-100"
                      }`}
                    >
                      <MoreVertical className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--border-subtle)] px-3 py-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0 flex items-center gap-2">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[var(--accent-blue)]/18 text-xs font-semibold text-[var(--accent-blue)]">
              {(user.display_name || "S").slice(0, 1).toUpperCase()}
            </span>
            <div className="min-w-0">
              <div className="truncate text-xs font-medium text-[var(--text-primary)]">
                {user.display_name}
              </div>
              <div className="truncate text-[10px] text-[var(--text-muted)]">
                {user.email}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onLogout}
            title="Sign out"
            aria-label="Sign out"
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-rose-500/12 hover:text-rose-500 transition-colors cursor-pointer"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>

        <div className="flex items-center justify-between">
          <button
            type="button"
            onClick={() => onOpenModal("settings")}
            className="flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] transition-colors cursor-pointer"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health
                  ? isOffline
                    ? "bg-amber-400"
                    : "bg-emerald-400"
                  : "bg-rose-400"
              }`}
            />
            <span className="truncate max-w-[155px]">{connectionLabel}</span>
          </button>

          <button
            type="button"
            onClick={() => onOpenModal("settings")}
            title="Settings & Provider Status"
            className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Floating Gemini-style Context Menu */}
      {contextMenu && (
        <div
          ref={menuRef}
          style={{
            left: contextMenu.x,
            top: contextMenu.y,
            boxShadow: "var(--shadow-popover)",
          }}
          className="fixed z-50 w-48 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5 text-[var(--text-primary)]"
        >
          {contextMenu.kind === "subject" ? (
            <>
              <ContextMenuItem
                icon={
                  contextSubjectPinned ? (
                    <PinOff className="h-3.5 w-3.5" />
                  ) : (
                    <Pin className="h-3.5 w-3.5" />
                  )
                }
                label={contextSubjectPinned ? "Unpin" : "Pin"}
                onClick={() => {
                  onTogglePinSubject(contextMenu.key);
                  setContextMenu(null);
                }}
              />
              <ContextMenuItem
                icon={<Pencil className="h-3.5 w-3.5" />}
                label="Rename"
                onClick={() => {
                  setEditingItem({ kind: "subject", key: contextMenu.key });
                  setEditingValue(contextMenu.key);
                  setContextMenu(null);
                }}
              />
              <ContextMenuItem
                icon={<Share2 className="h-3.5 w-3.5" />}
                label="Share subject"
                onClick={() => {
                  onShareSubject(contextMenu.key);
                  setContextMenu(null);
                }}
              />
              <div className="my-1 border-t border-[var(--border-subtle)]" />
              <ContextMenuItem
                icon={<Trash2 className="h-3.5 w-3.5" />}
                label="Delete"
                danger
                onClick={() => {
                  const targetKey = contextMenu.key;
                  setContextMenu(null);
                  void onDeleteSubject(targetKey);
                }}
              />
            </>
          ) : (
            <>
              <ContextMenuItem
                icon={<Share2 className="h-3.5 w-3.5" />}
                label="Share conversation"
                onClick={() => {
                  onShareChat(contextMenu.key);
                  setContextMenu(null);
                }}
              />
              <ContextMenuItem
                icon={
                  contextChat?.pinned ? (
                    <PinOff className="h-3.5 w-3.5" />
                  ) : (
                    <Pin className="h-3.5 w-3.5" />
                  )
                }
                label={contextChat?.pinned ? "Unpin" : "Pin"}
                onClick={() => {
                  onTogglePinChat(contextMenu.key);
                  setContextMenu(null);
                }}
              />
              <ContextMenuItem
                icon={<Pencil className="h-3.5 w-3.5" />}
                label="Rename"
                onClick={() => {
                  if (contextChat) {
                    setEditingItem({ kind: "chat", key: contextChat.id });
                    setEditingValue(contextChat.title);
                  }
                  setContextMenu(null);
                }}
              />
              <div className="my-1 border-t border-[var(--border-subtle)]" />
              <ContextMenuItem
                icon={<Trash2 className="h-3.5 w-3.5" />}
                label="Delete"
                danger
                onClick={() => {
                  onDeleteChat(contextMenu.key);
                  setContextMenu(null);
                }}
              />
            </>
          )}
        </div>
      )}
      </aside>
    </>
  );
}

function ContextMenuItem({
  icon,
  label,
  danger,
  onClick,
}: {
  icon: React.ReactNode;
  label: string;
  danger?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors cursor-pointer ${
        danger
          ? "text-rose-500 hover:bg-rose-500/12"
          : "text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]"
      }`}
    >
      <span className={danger ? "text-rose-500" : "text-[var(--text-muted)]"}>
        {icon}
      </span>
      <span>{label}</span>
    </button>
  );
}

function SidebarNavButton({
  icon,
  label,
  badge,
  active,
  onClick,
}: {
  icon: React.ReactNode;
  label: string;
  badge?: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-[13px] transition-colors cursor-pointer ${
        active
          ? "bg-[var(--bg-surface-hover)] text-[var(--text-primary)] font-medium"
          : "text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)]/70 hover:text-[var(--text-primary)]"
      }`}
    >
      <span className="flex items-center gap-2.5">
        <span>{icon}</span>
        <span>{label}</span>
      </span>
      {badge && (
        <span className="rounded-full bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-muted)]">
          {badge}
        </span>
      )}
    </button>
  );
}
