import { loadAuthToken } from "@/lib/storage";
import type {
  AuthSessionResponse,
  AuthUser,
  ChatHistoryItem,
  ChatMessage,
  ChatThread,
  CitationItem,
  DashboardSummary,
  DocumentItem,
  DocumentPagesResponse,
  FlashcardReviewSchedule,
  FlashcardsResponse,
  GalaxyChunksResponse,
  HealthResponse,
  LLMMode,
  ProviderPreference,
  QuizGenerateResponse,
  QuizGradeResponse,
  SearchTestResponse,
  SavedCitation,
  SharePayload,
  SM2Rating,
  StudyMode,
  SubjectCountItem,
  TraceStep,
  UploadJobStatus,
  UploadResponse,
} from "@/types/rag";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export const ACCEPTED_UPLOAD_EXTENSIONS =
  ".pdf,.pptx,.docx,.txt,.md,.png,.jpg,.jpeg,.webp,application/pdf,application/vnd.openxmlformats-officedocument.presentationml.presentation,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/markdown,image/png,image/jpeg,image/webp";

let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

export function getPdfUrl(docId: string): string {
  return `${API_BASE_URL}/pdf/${encodeURIComponent(docId)}`;
}


const BYOK_GROQ_STORAGE_KEY = "studyrag_byok_groq_key";
const BYOK_GEMINI_STORAGE_KEY = "studyrag_byok_gemini_key";

export interface ByokKeys {
  groqKey: string;
  geminiKey: string;
}

export interface QuotaStatus {
  used_today: number;
  daily_limit: number;
  remaining: number | null;
  using_byok: boolean;
}

export function loadByokKeys(): ByokKeys {
  if (typeof window === "undefined") return { groqKey: "", geminiKey: "" };
  try {
    return {
      groqKey: window.localStorage.getItem(BYOK_GROQ_STORAGE_KEY) || "",
      geminiKey: window.localStorage.getItem(BYOK_GEMINI_STORAGE_KEY) || "",
    };
  } catch {
    return { groqKey: "", geminiKey: "" };
  }
}

export function saveByokKeys(keys: ByokKeys): void {
  if (typeof window === "undefined") return;
  try {
    const g = keys.groqKey.trim();
    const m = keys.geminiKey.trim();
    if (g) window.localStorage.setItem(BYOK_GROQ_STORAGE_KEY, g);
    else window.localStorage.removeItem(BYOK_GROQ_STORAGE_KEY);
    if (m) window.localStorage.setItem(BYOK_GEMINI_STORAGE_KEY, m);
    else window.localStorage.removeItem(BYOK_GEMINI_STORAGE_KEY);
  } catch {
    // ignore storage quota errors
  }
}

export function clearByokKeys(): void {
  saveByokKeys({ groqKey: "", geminiKey: "" });
}

function buildAuthHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const token = loadAuthToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const byok = loadByokKeys();
  if (byok.groqKey && !headers.has("X-User-Groq-Key")) {
    headers.set("X-User-Groq-Key", byok.groqKey);
  }
  if (byok.geminiKey && !headers.has("X-User-Gemini-Key")) {
    headers.set("X-User-Gemini-Key", byok.geminiKey);
  }
  return headers;
}

// ~28 s in total: enough for a free-tier backend to wake from sleep.
const RETRY_DELAYS_MS = [1500, 4000, 8000, 15000];

function isRetryable(method: string, url: string): boolean {
  // Only retry requests that are safe to repeat: reads, and the login call.
  const m = method.toUpperCase();
  return m === "GET" || m === "HEAD" || (m === "POST" && url.endsWith("/auth/login"));
}

async function fetchWithRetry(url: string, init: RequestInit): Promise<Response> {
  // The free-tier backend sleeps when idle; the first request(s) can fail with a network
  // error or 502/503/504 while it wakes up. Retry with backoff instead of showing an error.
  const retryable = isRetryable(init.method || "GET", url);
  let lastError: unknown;
  for (let attempt = 0; attempt <= RETRY_DELAYS_MS.length; attempt++) {
    try {
      const res = await fetch(url, init);
      const transient = res.status === 502 || res.status === 503 || res.status === 504;
      if (!(retryable && transient) || attempt === RETRY_DELAYS_MS.length) return res;
    } catch (err) {
      lastError = err;
      const aborted = err instanceof DOMException && err.name === "AbortError";
      if (aborted || !retryable || attempt === RETRY_DELAYS_MS.length) throw err;
    }
    await new Promise((resolve) => setTimeout(resolve, RETRY_DELAYS_MS[attempt]));
  }
  throw lastError instanceof Error ? lastError : new Error("Network request failed");
}

async function apiFetch(
  url: string,
  init: RequestInit = {},
  options: { skipUnauthorizedCallback?: boolean } = {}
): Promise<Response> {
  const res = await fetchWithRetry(url, {
    ...init,
    credentials: "include",
    headers: buildAuthHeaders(init.headers),
  });
  if (
    res.status === 401 &&
    !options.skipUnauthorizedCallback &&
    unauthorizedHandler
  ) {
    unauthorizedHandler();
  }
  return res;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (data && typeof data.detail === "string") return data.detail;
    // FastAPI validation errors (422) come back as a list of {msg, loc}; show a readable line.
    if (data && Array.isArray(data.detail) && data.detail.length > 0) {
      const first = data.detail[0] as { msg?: string; loc?: unknown[] };
      const field = Array.isArray(first.loc) ? String(first.loc[first.loc.length - 1]) : "";
      return field && first.msg ? `Invalid ${field}: ${first.msg}` : "Invalid request.";
    }
  } catch {
    // ignore JSON parse failure
  }
  return `HTTP ${res.status} ${res.statusText}`.trim();
}

// ── Authentication ────────────────────────────────────────────────────────────

export async function signup(params: {
  email: string;
  password: string;
  remember_me: boolean;
}): Promise<AuthSessionResponse> {
  const res = await apiFetch(
    `${API_BASE_URL}/auth/signup`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function login(params: {
  email: string;
  password: string;
  remember_me: boolean;
}): Promise<AuthSessionResponse> {
  const res = await apiFetch(
    `${API_BASE_URL}/auth/login`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function logout(): Promise<void> {
  await apiFetch(
    `${API_BASE_URL}/auth/logout`,
    { method: "POST" },
    { skipUnauthorizedCallback: true }
  ).catch(() => undefined);
}

export async function fetchMe(): Promise<AuthUser> {
  const res = await apiFetch(
    `${API_BASE_URL}/auth/me`,
    { cache: "no-store" },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function forgotPassword(email: string): Promise<{
  status: string;
  message: string;
  delivery?: string;
  dev_notice?: string | null;
}> {
  const res = await apiFetch(
    `${API_BASE_URL}/auth/forgot-password`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function resetPassword(params: {
  email: string;
  code: string;
  new_password: string;
}): Promise<{ status: string; message: string }> {
  const res = await apiFetch(
    `${API_BASE_URL}/auth/reset-password`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

// ── Core Health & Documents ───────────────────────────────────────────────────

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await apiFetch(
    `${API_BASE_URL}/health`,
    { cache: "no-store" },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchDocuments(subject?: string): Promise<DocumentItem[]> {
  const url = new URL(`${API_BASE_URL}/documents`);
  if (subject) {
    url.searchParams.set("subject", subject);
  }
  const res = await apiFetch(url.toString(), { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchSubjects(): Promise<SubjectCountItem[]> {
  const res = await apiFetch(`${API_BASE_URL}/subjects`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function createSubjectFolder(
  name: string,
  pinned = false
): Promise<SubjectCountItem> {
  const res = await apiFetch(`${API_BASE_URL}/subjects`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, pinned }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function deleteSubjectFolder(name: string): Promise<void> {
  const res = await apiFetch(
    `${API_BASE_URL}/subjects/${encodeURIComponent(name)}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function fetchDocumentPages(
  docId: string
): Promise<DocumentPagesResponse> {
  const res = await apiFetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/pages`,
    { cache: "no-store" }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function uploadPdf(
  file: File,
  subject: string
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("subject", subject);

  const res = await apiFetch(`${API_BASE_URL}/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function enqueueUpload(
  file: File,
  subject: string
): Promise<UploadJobStatus> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("subject", subject);
  formData.append("background", "true");

  const res = await apiFetch(`${API_BASE_URL}/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchUploadStatus(
  jobId: string
): Promise<UploadJobStatus> {
  const res = await apiFetch(
    `${API_BASE_URL}/upload/status/${encodeURIComponent(jobId)}`,
    { cache: "no-store" }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function watchUploadJob(
  jobId: string,
  onUpdate: (job: UploadJobStatus) => void
): Promise<UploadJobStatus> {
  const isTerminal = (
    job: UploadJobStatus | null
  ): job is UploadJobStatus =>
    job !== null && (job.status === "completed" || job.status === "failed");

  let latest: UploadJobStatus | null = null;
  try {
    const res = await apiFetch(
      `${API_BASE_URL}/upload/events/${encodeURIComponent(jobId)}`,
      { cache: "no-store" }
    );
    if (res.ok && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handleBlock = (rawBlock: string) => {
        const trimmed = rawBlock.trim();
        if (!trimmed) return;
        const dataLines: string[] = [];
        for (const line of trimmed.split(/\r?\n/)) {
          if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length === 0) return;
        const parsed = JSON.parse(dataLines.join("\n")) as UploadJobStatus;
        latest = parsed;
        onUpdate(parsed);
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() ?? "";
        for (const part of parts) {
          handleBlock(part);
        }
        if (isTerminal(latest)) {
          return latest;
        }
      }
      if (buffer.trim()) {
        handleBlock(buffer);
      }
      if (isTerminal(latest)) {
        return latest;
      }
    }
  } catch {
    // Fall back to polling below
  }

  while (true) {
    const status = await fetchUploadStatus(jobId);
    onUpdate(status);
    if (status.status === "completed" || status.status === "failed") {
      return status;
    }
    await new Promise((resolve) => setTimeout(resolve, 450));
  }
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await apiFetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function renameSubject(
  oldSubject: string,
  newSubject: string
): Promise<{
  status: string;
  old_subject: string;
  new_subject: string;
  updated_documents: number;
}> {
  const res = await apiFetch(`${API_BASE_URL}/subjects/rename`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      old_subject: oldSubject,
      new_subject: newSubject,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function searchTest(params: {
  query: string;
  subject?: string | null;
  doc_id?: string | null;
  top_k?: number;
}): Promise<SearchTestResponse> {
  const res = await apiFetch(`${API_BASE_URL}/search-test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      subject: params.subject || null,
      doc_id: params.doc_id || null,
      top_k: params.top_k ?? 8,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchGalaxyChunks(params?: {
  subject?: string | null;
  doc_id?: string | null;
  limit?: number;
}): Promise<GalaxyChunksResponse> {
  const url = new URL(`${API_BASE_URL}/chunks/galaxy`);
  if (params?.subject) url.searchParams.set("subject", params.subject);
  if (params?.doc_id) url.searchParams.set("doc_id", params.doc_id);
  if (params?.limit) url.searchParams.set("limit", String(params.limit));
  const res = await apiFetch(url.toString(), { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

// ── Conversations & Chat ──────────────────────────────────────────────────────

export async function fetchConversations(): Promise<ChatThread[]> {
  const res = await apiFetch(`${API_BASE_URL}/conversations`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function patchConversation(
  conversationId: string,
  patch: { title?: string; pinned?: boolean }
): Promise<ChatThread> {
  const res = await apiFetch(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function deleteConversationApi(
  conversationId: string
): Promise<void> {
  const res = await apiFetch(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" }
  );
  if (!res.ok && res.status !== 404) {
    throw new Error(await parseErrorDetail(res));
  }
}

export interface StreamChatParams {
  message: string;
  history?: ChatHistoryItem[];
  conversation_id?: string;
  subject?: string | null;
  doc_id?: string | null;
  attached_doc_ids?: string[];
  mode?: LLMMode;
  provider?: ProviderPreference;
  study_mode?: StudyMode;
  strict_grounding?: boolean;
}

export interface StreamChatHandlers {
  onTrace: (trace: TraceStep) => void;
  onToken: (token: string) => void;
  onCitations: (citations: CitationItem[]) => void;
  onDone: (payload: {
    answer: string;
    model?: string | null;
    retries?: number;
    target_subject?: string | null;
  }) => void;
  onError: (detail: string) => void;
}

export async function streamChat(
  params: StreamChatParams,
  handlers: StreamChatHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await apiFetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: params.message,
      history: (params.history ?? []).slice(-6),
      conversation_id: params.conversation_id || null,
      subject: params.subject || null,
      doc_id: params.doc_id || null,
      attached_doc_ids: params.attached_doc_ids ?? [],
      mode: params.mode || "auto",
      provider: params.provider || "auto",
      study_mode: params.study_mode || "study",
      strict_grounding: params.strict_grounding ?? true,
    }),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processBlock = (rawBlock: string) => {
    const trimmed = rawBlock.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n");
    const parsed = JSON.parse(rawJson);

    if (eventName === "trace") {
      handlers.onTrace(parsed as TraceStep);
    } else if (eventName === "token") {
      handlers.onToken(String(parsed.token ?? ""));
    } else if (eventName === "citations") {
      handlers.onCitations((parsed.citations ?? []) as CitationItem[]);
    } else if (eventName === "done") {
      handlers.onDone(parsed);
    } else if (eventName === "error") {
      handlers.onError(String(parsed.detail ?? "Streaming error"));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      processBlock(part);
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}

// ── Flashcards, Dashboard, Study Activity & Feedback ──────────────────────────

export async function generateFlashcards(params: {
  subject?: string | null;
  doc_ids?: string[];
  topic?: string | null;
  count?: number;
  mode?: LLMMode;
  provider?: ProviderPreference;
}): Promise<FlashcardsResponse> {
  const body = JSON.stringify({
    subject: params.subject || "all",
    doc_ids: params.doc_ids ?? [],
    topic: params.topic || null,
    count: params.count ?? 10,
    mode: params.mode || "auto",
    provider: params.provider || "auto",
  });
  let lastErr: unknown = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await apiFetch(`${API_BASE_URL}/flashcards`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      });
      if (!res.ok) throw new Error(await parseErrorDetail(res));
      return await res.json();
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      if (attempt === 0 && /failed to fetch|networkerror|load failed/i.test(msg)) {
        await new Promise((r) => setTimeout(r, 1200));
        continue;
      }
      throw err;
    }
  }
  throw lastErr instanceof Error
    ? lastErr
    : new Error("Could not reach backend to generate flashcards. Please try again.");
}

export async function fetchPdfBlobUrl(docId: string): Promise<string> {
  const res = await apiFetch(`${API_BASE_URL}/pdf/${encodeURIComponent(docId)}`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function fetchSavedCitations(): Promise<SavedCitation[]> {
  const res = await apiFetch(`${API_BASE_URL}/citations`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function saveCitationToBackend(
  citation: SavedCitation
): Promise<SavedCitation> {
  const res = await apiFetch(`${API_BASE_URL}/citations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(citation),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function deleteSavedCitationFromBackend(
  citationId: string
): Promise<void> {
  const res = await apiFetch(
    `${API_BASE_URL}/citations/${encodeURIComponent(citationId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function submitFlashcardReview(params: {
  card_id: string;
  rating: SM2Rating;
  subject?: string | null;
  topic?: string | null;
  front?: string | null;
}): Promise<FlashcardReviewSchedule> {
  const res = await apiFetch(`${API_BASE_URL}/flashcards/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      card_id: params.card_id,
      rating: params.rating,
      subject: params.subject || null,
      topic: params.topic || null,
      front: params.front || null,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchFlashcardReviews(): Promise<
  FlashcardReviewSchedule[]
> {
  const res = await apiFetch(`${API_BASE_URL}/flashcards/reviews`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function generateQuiz(params: {
  subject?: string | null;
  doc_ids?: string[];
  topic?: string | null;
  count?: number;
  mode?: LLMMode;
  provider?: ProviderPreference;
}): Promise<QuizGenerateResponse> {
  const res = await apiFetch(`${API_BASE_URL}/quiz/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      subject: params.subject || "all",
      doc_ids: params.doc_ids ?? [],
      topic: params.topic || null,
      count: params.count ?? 7,
      mode: params.mode || "auto",
      provider: params.provider || "auto",
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function gradeQuiz(params: {
  quiz_id: string;
  answers: Array<{
    question_id: string;
    selected_option?: number | null;
    text_answer?: string | null;
  }>;
  mode?: LLMMode;
  provider?: ProviderPreference;
}): Promise<QuizGradeResponse> {
  const res = await apiFetch(`${API_BASE_URL}/quiz/grade`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchDashboard(): Promise<DashboardSummary> {
  const res = await apiFetch(`${API_BASE_URL}/dashboard`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function recordStudyActivity(params: {
  activity_type:
    | "flashcard_got_it"
    | "flashcard_review_again"
    | "quiz"
    | "chat"
    | "upload";
  subject?: string | null;
  topic?: string | null;
  score?: number | null;
  metadata?: Record<string, unknown>;
}): Promise<void> {
  const res = await apiFetch(`${API_BASE_URL}/study-activity`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      activity_type: params.activity_type,
      subject: params.subject || null,
      topic: params.topic || null,
      score: params.score ?? null,
      metadata: params.metadata ?? {},
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function submitFeedback(params: {
  conversation_id?: string | null;
  message_id?: string | null;
  query: string;
  retrieved_chunks: Array<Record<string, unknown>>;
  answer: string;
  rating: 1 | -1;
  citation_confidence?: number | null;
  grounded: boolean;
}): Promise<void> {
  const res = await apiFetch(`${API_BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function createShare(payload: {
  title: string;
  subject: string | null;
  messages: ChatMessage[];
}): Promise<SharePayload> {
  const res = await apiFetch(`${API_BASE_URL}/shares`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchShare(shareId: string): Promise<SharePayload> {
  const res = await apiFetch(
    `${API_BASE_URL}/shares/${encodeURIComponent(shareId)}`,
    { cache: "no-store" },
    { skipUnauthorizedCallback: true }
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}


export async function fetchQuota(): Promise<QuotaStatus> {
  const res = await apiFetch(`${API_BASE_URL}/quota`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}
