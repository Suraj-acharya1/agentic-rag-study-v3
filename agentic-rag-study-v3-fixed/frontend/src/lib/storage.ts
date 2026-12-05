import type {
  AuthUser,
  ChatThread,
  SavedCitation,
  UserPreferences,
} from "@/types/rag";

const TOKEN_KEY = "studyrag_auth_token_v2";
const USER_KEY = "studyrag_auth_user_v2";
const CHATS_PREFIX = "studyrag_chats_v2";
const SUBJECTS_PREFIX = "studyrag_custom_subjects_v2";
const PINNED_SUBJECTS_PREFIX = "studyrag_pinned_subjects_v2";
const CITATIONS_PREFIX = "studyrag_saved_citations_v2";
const PREFS_KEY = "studyrag_prefs_v1";

export const DEFAULT_PREFERENCES: UserPreferences = {
  theme: "dark",
  showReasoning: true,
  strictGrounding: true,
  offlineMode: false,
  provider: "auto",
  studyMode: "study",
  lowPower3D: false,
};

function readJson<T>(key: string, fallback: T): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function writeJson<T>(key: string, value: T): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // ignore storage quota errors
  }
}

function scopedKey(prefix: string, userId?: string | null): string {
  return `${prefix}_${userId || "anon"}`;
}

export function saveAuthSession(
  token: string,
  user: AuthUser,
  rememberMe: boolean
): void {
  if (typeof window === "undefined") return;
  try {
    const primary = rememberMe ? window.localStorage : window.sessionStorage;
    const secondary = rememberMe ? window.sessionStorage : window.localStorage;
    secondary.removeItem(TOKEN_KEY);
    secondary.removeItem(USER_KEY);
    primary.setItem(TOKEN_KEY, token);
    primary.setItem(USER_KEY, JSON.stringify(user));
  } catch {
    // ignore storage errors
  }
}

export function loadAuthToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return (
      window.sessionStorage.getItem(TOKEN_KEY) ||
      window.localStorage.getItem(TOKEN_KEY)
    );
  } catch {
    return null;
  }
}

export function loadStoredAuthUser(): AuthUser | null {
  if (typeof window === "undefined") return null;
  try {
    const raw =
      window.sessionStorage.getItem(USER_KEY) ||
      window.localStorage.getItem(USER_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as AuthUser;
  } catch {
    return null;
  }
}

export function clearAuthSession(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(TOKEN_KEY);
    window.localStorage.removeItem(USER_KEY);
    window.sessionStorage.removeItem(TOKEN_KEY);
    window.sessionStorage.removeItem(USER_KEY);
  } catch {
    // ignore
  }
}

export function loadChats(userId?: string | null): ChatThread[] {
  return readJson<ChatThread[]>(scopedKey(CHATS_PREFIX, userId), []);
}

export function saveChats(chats: ChatThread[], userId?: string | null): void {
  writeJson(scopedKey(CHATS_PREFIX, userId), chats);
}

export function loadCustomSubjects(userId?: string | null): string[] {
  return readJson<string[]>(scopedKey(SUBJECTS_PREFIX, userId), []);
}

export function saveCustomSubjects(
  subjects: string[],
  userId?: string | null
): void {
  writeJson(scopedKey(SUBJECTS_PREFIX, userId), subjects);
}

export function loadPinnedSubjects(userId?: string | null): string[] {
  return readJson<string[]>(scopedKey(PINNED_SUBJECTS_PREFIX, userId), []);
}

export function savePinnedSubjects(
  subjects: string[],
  userId?: string | null
): void {
  writeJson(scopedKey(PINNED_SUBJECTS_PREFIX, userId), subjects);
}

export function loadSavedCitations(userId?: string | null): SavedCitation[] {
  return readJson<SavedCitation[]>(scopedKey(CITATIONS_PREFIX, userId), []);
}

export function saveSavedCitations(
  citations: SavedCitation[],
  userId?: string | null
): void {
  writeJson(scopedKey(CITATIONS_PREFIX, userId), citations);
}

export function loadPreferences(): UserPreferences {
  const stored = readJson<Partial<UserPreferences>>(PREFS_KEY, {});
  return { ...DEFAULT_PREFERENCES, ...stored };
}

export function savePreferences(prefs: UserPreferences): void {
  writeJson(PREFS_KEY, prefs);
}
