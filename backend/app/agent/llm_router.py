from __future__ import annotations

from contextvars import ContextVar, Token
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Literal, Optional, Sequence

import httpx

logger = logging.getLogger(__name__)

LLMMode = Literal["auto", "cloud", "offline"]
ModelTier = Literal["fast", "smart"]
ProviderPreference = Literal["auto", "groq", "gemini", "ollama"]

GROQ_HIGH_TPM_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
}

_MODE_PROVIDER_ORDER: dict[str, tuple[str, ...]] = {
    "auto": ("groq", "gemini", "ollama"),
    "cloud": ("groq", "gemini"),
    "offline": ("ollama",),
}

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)

DEFAULT_TIER_MODEL_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "fast": {
        "groq": ("openai/gpt-oss-20b",),
        "gemini": ("gemini-3.5-flash-lite", "gemini-3.8-flash"),
        "ollama": ("qwen3:8b",),
    },
    "smart": {
        "groq": ("openai/gpt-oss-120b",),
        "gemini": ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
        "ollama": ("qwen3:8b",),
    },
}


def _strip_provider_prefix(provider: str, model: str) -> str:
    cleaned = model.strip()
    prefix = f"{provider}/"
    if cleaned.startswith(prefix):
        return cleaned[len(prefix) :]
    return cleaned


@dataclass(frozen=True)
class ModelTarget:
    provider: str
    model: str
    endpoint: str
    api_key: Optional[str] = None

    @property
    def display_name(self) -> str:
        return f"{self.provider}/{self.model}"


@dataclass
class LLMCompletionResult:
    content: str
    model: str
    provider: str


@dataclass
class LLMStreamChunk:
    token: str
    model: str
    provider: str


class LLMRouterError(RuntimeError):
    """Raised when every model in the fallback chain fails."""


class ProviderHTTPError(RuntimeError):
    """HTTP error returned by an upstream OpenAI-compatible provider."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_configured_key(value: Optional[str]) -> bool:
    return bool(value and value.strip() and value.strip() not in _PLACEHOLDER_KEYS)


_SECRET_QUERY_RE = re.compile(r"([?&](?:key|api_key|token|access_token)=)[^&\s'\"]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_AI_KEY_RE = re.compile(r"\b(AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,})\b")


def sanitize_error_message(
    raw: Any,
    secrets: Sequence[Optional[str]] = (),
) -> str:
    """Redact API keys, query parameters (?key=...), and Bearer tokens from error strings."""
    text = str(raw or "")
    text = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _AI_KEY_RE.sub("[REDACTED]", text)
    for secret in secrets:
        if secret and len(secret.strip()) >= 6:
            text = text.replace(secret.strip(), "[REDACTED]")
    return text


def format_friendly_llm_error(
    raw: Any,
    secrets: Sequence[Optional[str]] = (),
) -> str:
    """
    Convert verbose provider JSON/tracebacks into a crisp, 1-line user-friendly message
    with zero leaked keys or raw stack traces.
    """
    cleaned = sanitize_error_message(raw, secrets=secrets)
    lowered = cleaned.lower()
    if "no configured llm providers" in lowered:
        return "No AI provider is configured yet — add a Groq or Gemini key or enable Offline Ollama mode."
    if "413" in lowered or "payload too large" in lowered or "request too large" in lowered or "tokens per minute" in lowered:
        return "Your study context was too large for the free token limit — try asking about a single topic or subject."
    if "429" in lowered or "rate limit" in lowered or "too many requests" in lowered:
        return "The AI provider is temporarily rate-limited — please wait a few seconds and try again."
    if "timed out" in lowered or "timeout" in lowered or "connect" in lowered:
        return "Could not reach the AI provider in time — check your network connection or try again shortly."
    return "The AI service encountered a temporary error — please retry in a moment."


def _is_http_413_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 413:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "413",
            "payload too large",
            "request entity too large",
            "request too large",
            "tokens per minute",
            "reduce your message",
        )
    )


def _is_http_429_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("429", "rate limit", "ratelimit", "too many requests")
    )


def _trim_messages_for_budget(
    messages: Sequence[dict[str, str]],
    max_chars: int = 14000,
) -> list[dict[str, str]]:
    """
    Trim oversized prompt context down to `max_chars` (14,000 chars ~ 3,500 tokens)
    while keeping the system prompt and the user's actual question intact.
    """
    copied = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    total = sum(len(m["content"]) for m in copied)
    if total <= max_chars or not copied:
        return copied

    # Preserve non-final system message (cap lightly at 2,200 chars) and spend remaining budget on final prompt
    budget = max(2000, max_chars)
    for idx in range(len(copied) - 1):
        cap = min(2200, max(400, budget // 3))
        if len(copied[idx]["content"]) > cap:
            copied[idx]["content"] = copied[idx]["content"][:cap]
        budget -= len(copied[idx]["content"])

    last = copied[-1]["content"]
    keep_len = max(1200, budget)
    if len(last) > keep_len:
        # Preserve trailing user question (~1200 chars) and leading sources within budget
        tail_len = min(1200, keep_len // 3)
        head_len = max(400, keep_len - tail_len - 48)
        copied[-1]["content"] = (
            f"{last[:head_len]}\n...[context trimmed to fit token limit]...\n{last[-tail_len:]}"
        )
    return copied


def _is_fallback_error(exc: Exception) -> bool:
    """Return True if an exception should trigger fallback to the next model/provider."""
    if isinstance(
        exc,
        (
            ProviderHTTPError,
            httpx.HTTPStatusError,
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.TransportError,
            ConnectionError,
            TimeoutError,
            OSError,
        ),
    ):
        return True

    status = getattr(exc, "status_code", None)
    if status in {400, 401, 403, 404, 408, 413, 422, 429, 500, 502, 503, 504}:
        return True

    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "413",
            "429",
            "payload too large",
            "request entity too large",
            "request too large",
            "tokens per minute",
            "tpm",
            "reduce your message",
            "rate limit",
            "ratelimit",
            "too many requests",
            "not found",
            "does not exist",
            "bad request",
            "authentication",
            "invalid api key",
            "connection",
            "timed out",
            "timeout",
            "unavailable",
            "empty stream",
        )
    )


def _extract_chunk_text(chunk: Any) -> str:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                return str(content)
            message = choices[0].get("message") or {}
            if message.get("content"):
                return str(message["content"])
        return ""
    choices = getattr(chunk, "choices", None) or []
    if choices:
        delta = getattr(choices[0], "delta", None)
        if delta is not None:
            return str(getattr(delta, "content", None) or "")
    return ""


def _extract_completion_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            return str(message.get("content") or "")
        return ""
    choices = getattr(response, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        if message is not None:
            return str(getattr(message, "content", None) or "")
    return ""



_USER_BYOK_KEYS: ContextVar[tuple[Optional[str], Optional[str]]] = ContextVar(
    "user_byok_keys", default=(None, None)
)


def set_request_byok_keys(
    groq_key: Optional[str], gemini_key: Optional[str]
) -> Token[tuple[Optional[str], Optional[str]]]:
    g = (groq_key or "").strip() or None
    m = (gemini_key or "").strip() or None
    return _USER_BYOK_KEYS.set((g, m))


def reset_request_byok_keys(token: Token[tuple[Optional[str], Optional[str]]]) -> None:
    _USER_BYOK_KEYS.reset(token)


def has_request_byok_keys() -> bool:
    g, m = _USER_BYOK_KEYS.get()
    return bool(g or m)


class LLMRouter:
    """
    Direct async httpx OpenAI-compatible LLM router with automatic fallback,
    HTTP 413 14k-char trim retry + Llama-4-Scout (30k TPM) failover before Gemini,
    and clean 1-line friendly errors.
    """

    def __init__(
        self,
        default_mode: LLMMode = "auto",
        groq_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        ollama_host: str = "http://localhost:11434",
        timeout: float = 45.0,
        acompletion_fn: Optional[Callable[..., Any]] = None,
        tier_models: Optional[dict[str, dict[str, tuple[str, ...]]]] = None,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        if default_mode not in _MODE_PROVIDER_ORDER:
            raise ValueError(f"Unsupported LLM mode: {default_mode}")
        self.default_mode: LLMMode = default_mode
        self.groq_api_key = groq_api_key
        self.gemini_api_key = gemini_api_key
        self.ollama_host = ollama_host.rstrip("/")
        self.timeout = timeout
        self._acompletion_fn = acompletion_fn
        self.tier_models = tier_models or DEFAULT_TIER_MODEL_MAP
        self._http_transport = http_transport

    @property
    def _active_groq_key(self) -> Optional[str]:
        user_groq, _ = _USER_BYOK_KEYS.get()
        return user_groq or self.groq_api_key

    @property
    def _active_gemini_key(self) -> Optional[str]:
        _, user_gemini = _USER_BYOK_KEYS.get()
        return user_gemini or self.gemini_api_key

    def _build_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(
            connect=10.0,
            read=self.timeout,
            write=15.0,
            pool=10.0,
        )
        kwargs: dict[str, Any] = {"timeout": timeout}
        if self._http_transport is not None:
            kwargs["transport"] = self._http_transport
        return httpx.AsyncClient(**kwargs)

    def resolve_chain(
        self,
        tier: ModelTier,
        mode: Optional[LLMMode] = None,
        include_unconfigured: bool = False,
        preferred_provider: Optional[ProviderPreference] = None,
    ) -> list[ModelTarget]:
        active_mode = mode or self.default_mode
        if active_mode not in _MODE_PROVIDER_ORDER:
            raise ValueError(f"Unsupported LLM mode: {active_mode}")

        providers = list(_MODE_PROVIDER_ORDER[active_mode])
        if (
            preferred_provider
            and preferred_provider != "auto"
            and preferred_provider in providers
        ):
            providers = [preferred_provider] + [
                p for p in providers if p != preferred_provider
            ]
        tier_map = self.tier_models[tier]
        targets: list[ModelTarget] = []

        for provider in providers:
            models = tier_map.get(provider, ())
            if provider == "groq":
                if not include_unconfigured and not _is_configured_key(
                    self._active_groq_key
                ):
                    continue
                for raw_model in models:
                    targets.append(
                        ModelTarget(
                            provider="groq",
                            model=_strip_provider_prefix("groq", raw_model),
                            endpoint=GROQ_ENDPOINT,
                            api_key=self._active_groq_key,
                        )
                    )
            elif provider == "gemini":
                if not include_unconfigured and not _is_configured_key(
                    self._active_gemini_key
                ):
                    continue
                for raw_model in models:
                    targets.append(
                        ModelTarget(
                            provider="gemini",
                            model=_strip_provider_prefix("gemini", raw_model),
                            endpoint=GEMINI_ENDPOINT,
                            api_key=self._active_gemini_key,
                        )
                    )
            elif provider == "ollama":
                endpoint = f"{self.ollama_host}/v1/chat/completions"
                for raw_model in models:
                    targets.append(
                        ModelTarget(
                            provider="ollama",
                            model=_strip_provider_prefix("ollama", raw_model),
                            endpoint=endpoint,
                        )
                    )

        return targets

    @staticmethod
    def _build_headers(target: ModelTarget) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"
        return headers

    def _enqueue_groq_recovery(
        self,
        *,
        exc: Exception,
        target: ModelTarget,
        queue: list[ModelTarget],
        active_messages: list[dict[str, str]],
        original_messages: Sequence[dict[str, str]],
        trimmed_413_done: bool,
        scout_injected: bool,
    ) -> tuple[list[dict[str, str]], bool, bool]:
        """
        Handle Groq HTTP 413 (trim once to 14,000 chars + route to Llama-4-Scout 30k TPM)
        and HTTP 429 (failover to Llama-4-Scout before Gemini).
        """
        if target.provider != "groq":
            return active_messages, trimmed_413_done, scout_injected

        is_413 = _is_http_413_error(exc)
        is_429 = _is_http_429_error(exc)
        next_msgs = active_messages

        if is_413 and not trimmed_413_done:
            next_msgs = _trim_messages_for_budget(original_messages, max_chars=14000)
            trimmed_413_done = True
            if target.model == GROQ_HIGH_TPM_MODEL:
                queue.insert(0, target)
                return next_msgs, trimmed_413_done, scout_injected

        if (is_413 or is_429) and not scout_injected and target.model != GROQ_HIGH_TPM_MODEL:
            queue.insert(
                0,
                ModelTarget(
                    provider="groq",
                    model=GROQ_HIGH_TPM_MODEL,
                    endpoint=GROQ_ENDPOINT,
                    api_key=target.api_key or self._active_groq_key,
                ),
            )
            scout_injected = True
            if is_413 and not trimmed_413_done:
                next_msgs = _trim_messages_for_budget(original_messages, max_chars=14000)
                trimmed_413_done = True

        return next_msgs, trimmed_413_done, scout_injected

    async def acomplete(
        self,
        messages: Sequence[dict[str, str]],
        tier: ModelTier = "fast",
        mode: Optional[LLMMode] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        preferred_provider: Optional[ProviderPreference] = None,
    ) -> LLMCompletionResult:
        targets = self.resolve_chain(
            tier=tier,
            mode=mode,
            preferred_provider=preferred_provider,
        )
        if not targets:
            raise LLMRouterError(
                format_friendly_llm_error(
                    f"No configured LLM providers available for mode='{mode or self.default_mode}'."
                )
            )

        queue = list(targets)
        active_messages = [dict(m) for m in messages]
        trimmed_413_done = False
        scout_injected = any(
            t.provider == "groq" and t.model == GROQ_HIGH_TPM_MODEL for t in targets
        )
        errors: list[str] = []

        while queue:
            target = queue.pop(0)
            payload = {
                "model": target.model,
                "messages": list(active_messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }

            try:
                if self._acompletion_fn is not None:
                    response = await self._acompletion_fn(
                        model=target.display_name,
                        messages=list(active_messages),
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=self.timeout,
                        stream=False,
                        api_key=target.api_key,
                        api_base=target.endpoint,
                    )
                    content = _extract_completion_text(response)
                    return LLMCompletionResult(
                        content=content,
                        model=target.display_name,
                        provider=target.provider,
                    )

                async with self._build_client() as client:
                    resp = await client.post(
                        target.endpoint,
                        headers=self._build_headers(target),
                        json=payload,
                    )
                    if resp.status_code >= 400:
                        raise ProviderHTTPError(
                            resp.status_code,
                            f"HTTP {resp.status_code}: {resp.text[:300]}",
                        )
                    content = _extract_completion_text(resp.json())
                    return LLMCompletionResult(
                        content=content,
                        model=target.display_name,
                        provider=target.provider,
                    )
            except Exception as exc:
                safe_err = sanitize_error_message(
                    exc, secrets=(self._active_groq_key, self._active_gemini_key)
                )
                errors.append(f"{target.display_name}: {safe_err}")
                active_messages, trimmed_413_done, scout_injected = (
                    self._enqueue_groq_recovery(
                        exc=exc,
                        target=target,
                        queue=queue,
                        active_messages=active_messages,
                        original_messages=messages,
                        trimmed_413_done=trimmed_413_done,
                        scout_injected=scout_injected,
                    )
                )
                if _is_fallback_error(exc):
                    logger.warning(
                        "LLM fallback triggered on %s: %s", target.display_name, safe_err
                    )
                    continue
                raise RuntimeError(
                    format_friendly_llm_error(
                        safe_err, secrets=(self._active_groq_key, self._active_gemini_key)
                    )
                ) from exc

        raise LLMRouterError(
            format_friendly_llm_error(
                " | ".join(errors), secrets=(self._active_groq_key, self._active_gemini_key)
            )
        )

    async def astream(
        self,
        messages: Sequence[dict[str, str]],
        tier: ModelTier = "smart",
        mode: Optional[LLMMode] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        preferred_provider: Optional[ProviderPreference] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        targets = self.resolve_chain(
            tier=tier,
            mode=mode,
            preferred_provider=preferred_provider,
        )
        if not targets:
            raise LLMRouterError(
                format_friendly_llm_error(
                    f"No configured LLM providers available for mode='{mode or self.default_mode}'."
                )
            )

        queue = list(targets)
        active_messages = [dict(m) for m in messages]
        trimmed_413_done = False
        scout_injected = any(
            t.provider == "groq" and t.model == GROQ_HIGH_TPM_MODEL for t in targets
        )
        errors: list[str] = []

        while queue:
            target = queue.pop(0)
            emitted_any = False
            payload = {
                "model": target.model,
                "messages": list(active_messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }

            try:
                if self._acompletion_fn is not None:
                    stream_resp = await self._acompletion_fn(
                        model=target.display_name,
                        messages=list(active_messages),
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=self.timeout,
                        stream=True,
                        api_key=target.api_key,
                        api_base=target.endpoint,
                    )
                    if hasattr(stream_resp, "__aiter__"):
                        async for chunk in stream_resp:
                            token = _extract_chunk_text(chunk)
                            if token:
                                emitted_any = True
                                yield LLMStreamChunk(
                                    token=token,
                                    model=target.display_name,
                                    provider=target.provider,
                                )
                        if not emitted_any:
                            raise RuntimeError(
                                f"Empty stream returned by {target.display_name}"
                            )
                        return

                    content = _extract_completion_text(stream_resp)
                    if content:
                        emitted_any = True
                        yield LLMStreamChunk(
                            token=content,
                            model=target.display_name,
                            provider=target.provider,
                        )
                    return

                async with self._build_client() as client:
                    async with client.stream(
                        "POST",
                        target.endpoint,
                        headers=self._build_headers(target),
                        json=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            raw_err = (await resp.aread()).decode(
                                "utf-8", errors="replace"
                            )
                            raise ProviderHTTPError(
                                resp.status_code,
                                f"HTTP {resp.status_code}: {raw_err[:300]}",
                            )

                        async for raw_line in resp.aiter_lines():
                            line = raw_line.strip()
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                parsed = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            token = _extract_chunk_text(parsed)
                            if token:
                                emitted_any = True
                                yield LLMStreamChunk(
                                    token=token,
                                    model=target.display_name,
                                    provider=target.provider,
                                )

                if not emitted_any:
                    raise RuntimeError(f"Empty stream returned by {target.display_name}")
                return
            except Exception as exc:
                safe_err = sanitize_error_message(
                    exc, secrets=(self._active_groq_key, self._active_gemini_key)
                )
                errors.append(f"{target.display_name}: {safe_err}")
                if not emitted_any:
                    active_messages, trimmed_413_done, scout_injected = (
                        self._enqueue_groq_recovery(
                            exc=exc,
                            target=target,
                            queue=queue,
                            active_messages=active_messages,
                            original_messages=messages,
                            trimmed_413_done=trimmed_413_done,
                            scout_injected=scout_injected,
                        )
                    )
                if not emitted_any and _is_fallback_error(exc):
                    logger.warning(
                        "LLM stream fallback triggered on %s: %s",
                        target.display_name,
                        safe_err,
                    )
                    continue
                raise RuntimeError(
                    format_friendly_llm_error(
                        safe_err, secrets=(self._active_groq_key, self._active_gemini_key)
                    )
                ) from exc

        raise LLMRouterError(
            format_friendly_llm_error(
                " | ".join(errors), secrets=(self._active_groq_key, self._active_gemini_key)
            )
        )
