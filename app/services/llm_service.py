"""Secure, OpenAI-compatible chat-completions integration.

The service is the only place that reads the provider API key. It supports
synchronous completions and streaming (SSE) completions, retries only failures
that are safe to retry, and translates provider failures into small, public
error objects. Prompts, completions, and credentials are never logged.

Any provider that implements the OpenAI ``POST /chat/completions`` contract can
be used: OpenAI, Azure-compatible gateways, Groq, OpenRouter, Together, or a
local vLLM/Ollama-compatible server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import urlsplit

import httpx

import config
from app.logging_config import log_event
from app.version import APP_VERSION

CHAT_COMPLETIONS_PATH = "chat/completions"
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
AUTH_STATUS_CODES = frozenset({401, 403})
INVALID_REQUEST_STATUS_CODES = frozenset({400, 404, 409, 413, 422})
MAX_RETRY_AFTER_SECONDS = 60.0
MAX_API_KEY_LENGTH = 4096
MAX_FINISH_REASON_LENGTH = 50


# ---------------------------------------------------------------------------
# Public exceptions
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Base class for safe, client-facing LLM failures."""

    code = "llm_error"
    http_status = 502
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        provider_status: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider_status = provider_status
        self.retry_after_seconds = retry_after_seconds

    def public_payload(self) -> dict[str, Any]:
        """Return a JSON-safe error object with no provider internals."""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.retry_after_seconds is not None:
            payload["retry_after_seconds"] = round(
                self.retry_after_seconds, 2
            )
        return payload


class LLMConfigurationError(LLMError):
    """The server-side LLM configuration is invalid."""

    code = "llm_configuration_error"
    http_status = 503


class LLMNotConfiguredError(LLMError):
    """No provider API key is configured on the server."""

    code = "llm_not_configured"
    http_status = 503


class LLMAuthenticationError(LLMError):
    """The provider rejected the configured credentials."""

    code = "llm_authentication_failed"


class LLMRateLimitError(LLMError):
    """The provider is rate limiting this server."""

    code = "llm_rate_limited"
    http_status = 429
    retryable = True


class LLMTimeoutError(LLMError):
    """The provider did not answer within the configured timeout."""

    code = "llm_timeout"
    http_status = 504
    retryable = True


class LLMNetworkError(LLMError):
    """The provider could not be reached."""

    code = "llm_network_error"
    retryable = True


class LLMProviderError(LLMError):
    """The provider returned a server-side error."""

    code = "llm_provider_error"

    def __init__(
        self,
        message: str,
        *,
        provider_status: int | None = None,
        retry_after_seconds: float | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message,
            provider_status=provider_status,
            retry_after_seconds=retry_after_seconds,
        )
        self.retryable = retryable


class LLMInvalidRequestError(LLMError):
    """The provider rejected the request body."""

    code = "llm_invalid_request"
    http_status = 422


class LLMMalformedResponseError(LLMError):
    """The provider returned a body that did not match the API contract."""

    code = "llm_malformed_response"


class LLMEmptyResponseError(LLMError):
    """The provider returned a successful response with no content."""

    code = "llm_empty_response"


class LLMStreamInterruptedError(LLMError):
    """A streaming response ended before a usable completion arrived."""

    code = "llm_stream_interrupted"


# ---------------------------------------------------------------------------
# Settings and result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMSettings:
    """Validated, non-logged LLM settings resolved from the environment."""

    api_key: str | None = field(default=None, repr=False)
    base_url: str = config.LLM_BASE_URL
    model: str = config.LLM_MODEL
    temperature: float = config.LLM_TEMPERATURE
    max_tokens: int = config.LLM_MAX_TOKENS
    timeout_seconds: float = config.LLM_TIMEOUT_SECONDS
    connect_timeout_seconds: float = config.LLM_CONNECT_TIMEOUT_SECONDS
    max_retries: int = config.LLM_MAX_RETRIES
    retry_base_delay_seconds: float = config.LLM_RETRY_BASE_DELAY_SECONDS
    retry_max_delay_seconds: float = config.LLM_RETRY_MAX_DELAY_SECONDS
    system_prompt: str = config.LLM_SYSTEM_PROMPT

    @property
    def is_configured(self) -> bool:
        """Return whether a provider credential is present."""
        return bool(self.api_key)

    @property
    def provider_host(self) -> str:
        """Return the provider host for non-secret status displays."""
        return urlsplit(self.base_url).netloc

    @classmethod
    def from_environment(cls) -> "LLMSettings":
        """Resolve settings from environment variables and validated defaults."""
        raw_key = os.environ.get(config.LLM_API_KEY_ENV_VAR)
        api_key = raw_key.strip() if raw_key and raw_key.strip() else None
        if api_key is not None and (
            len(api_key) > MAX_API_KEY_LENGTH
            or any(character in api_key for character in "\r\n\0")
        ):
            raise LLMConfigurationError(
                "The server-side AI credential format is invalid."
            )

        def env_or_default(name: str, default: str) -> str:
            raw = os.environ.get(name)
            return raw.strip() if raw is not None and raw.strip() else default

        try:
            base_url = config.validate_llm_base_url(
                env_or_default("VJ_LLM_BASE_URL", config.LLM_BASE_URL)
            )
            model = config.validate_llm_model(
                env_or_default("VJ_LLM_MODEL", config.LLM_MODEL)
            )
            temperature = config.validate_llm_temperature(
                env_or_default(
                    "VJ_LLM_TEMPERATURE", str(config.LLM_TEMPERATURE)
                )
            )
            max_tokens = config.validate_llm_max_tokens(
                env_or_default("VJ_LLM_MAX_TOKENS", str(config.LLM_MAX_TOKENS))
            )
            timeout_seconds = config.validate_llm_timeout(
                env_or_default(
                    "VJ_LLM_TIMEOUT_SECONDS", str(config.LLM_TIMEOUT_SECONDS)
                )
            )
            connect_timeout_seconds = config.validate_llm_timeout(
                env_or_default(
                    "VJ_LLM_CONNECT_TIMEOUT_SECONDS",
                    str(config.LLM_CONNECT_TIMEOUT_SECONDS),
                ),
                field="LLM_CONNECT_TIMEOUT_SECONDS",
            )
            max_retries = config.validate_llm_max_retries(
                env_or_default(
                    "VJ_LLM_MAX_RETRIES", str(config.LLM_MAX_RETRIES)
                )
            )
            retry_base_delay_seconds = config.validate_llm_retry_delay(
                env_or_default(
                    "VJ_LLM_RETRY_BASE_DELAY_SECONDS",
                    str(config.LLM_RETRY_BASE_DELAY_SECONDS),
                ),
                field="LLM_RETRY_BASE_DELAY_SECONDS",
            )
            retry_max_delay_seconds = config.validate_llm_retry_delay(
                env_or_default(
                    "VJ_LLM_RETRY_MAX_DELAY_SECONDS",
                    str(config.LLM_RETRY_MAX_DELAY_SECONDS),
                ),
                field="LLM_RETRY_MAX_DELAY_SECONDS",
            )
            system_prompt = config.validate_llm_system_prompt(
                env_or_default(
                    "VJ_LLM_SYSTEM_PROMPT", config.LLM_SYSTEM_PROMPT
                )
            )
        except config.ConfigurationError as exc:
            raise LLMConfigurationError(
                "The server-side AI configuration is invalid. "
                "Check the VJ_LLM_* environment variables."
            ) from exc

        if retry_max_delay_seconds < retry_base_delay_seconds:
            raise LLMConfigurationError(
                "The server-side AI retry delays are invalid. "
                "LLM_RETRY_MAX_DELAY_SECONDS must be at least the base delay."
            )

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            max_retries=max_retries,
            retry_base_delay_seconds=retry_base_delay_seconds,
            retry_max_delay_seconds=retry_max_delay_seconds,
            system_prompt=system_prompt,
        )


@dataclass(frozen=True)
class LLMCompletion:
    """One complete, validated assistant response."""

    id: str
    model: str
    content: str
    finish_reason: str
    usage: dict[str, int] | None
    created_at: str
    provider_status: int = 200


@dataclass(frozen=True)
class LLMStreamChunk:
    """One incremental piece of a streaming completion."""

    delta: str = ""
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    provider_id: str | None = None
    model: str | None = None


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class LLMService:
    """Reusable OpenAI-compatible chat-completions client."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.settings = settings or LLMSettings.from_environment()
        self._transport = transport
        self._sleep = sleep or asyncio.sleep

    # -- public API ---------------------------------------------------------

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        request_id: str | None = None,
    ) -> LLMCompletion:
        """Return one complete assistant message, with safe retries."""
        self._ensure_configured()
        self._validate_messages(messages)
        payload = self._payload(messages, stream=False)
        started = time.perf_counter()
        attempts = 0

        self._log_started(request_id, messages, stream=False)
        async with self._new_client() as client:
            while True:
                attempts += 1
                try:
                    response = await client.post(
                        self._completions_url(),
                        json=payload,
                        headers=self._headers("application/json"),
                    )
                    if response.status_code >= 400:
                        error = self._error_from_status(response)
                        if error.retryable and attempts <= self.settings.max_retries:
                            await self._retry_wait(
                                error,
                                attempts,
                                request_id=request_id,
                                stream=False,
                            )
                            continue
                        self._log_failed(
                            request_id,
                            error,
                            attempts,
                            stream=False,
                        )
                        raise error
                    completion = self._parse_completion(response)
                    self._log_completed(
                        request_id,
                        completion,
                        started,
                        attempts=attempts,
                        stream=False,
                    )
                    return completion
                except LLMError:
                    raise
                except httpx.TimeoutException as exc:
                    error = LLMTimeoutError(
                        "The AI provider did not respond in time. "
                        "Please try again."
                    )
                    self._log_retryable_failure(request_id, error, attempts)
                except httpx.TransportError as exc:
                    error = LLMNetworkError(
                        "The AI provider could not be reached. "
                        "Please try again."
                    )
                    self._log_retryable_failure(request_id, error, attempts)
                except httpx.HTTPError as exc:
                    raise LLMProviderError(
                        "The AI request could not be completed."
                    ) from exc

                if attempts > self.settings.max_retries:
                    self._log_failed(
                        request_id,
                        error,
                        attempts,
                        stream=False,
                    )
                    raise error
                await self._retry_wait(
                    error,
                    attempts,
                    request_id=request_id,
                    stream=False,
                )

    async def open_stream(
        self,
        messages: list[dict[str, str]],
        *,
        request_id: str | None = None,
    ) -> "LLMStream":
        """Open a streaming completion before any response bytes are sent.

        Retries happen only here, before the client has received any content.
        The returned handle owns its HTTP resources and must be closed.
        """
        self._ensure_configured()
        self._validate_messages(messages)
        payload = self._payload(messages, stream=True)
        started = time.perf_counter()
        attempts = 0

        self._log_started(request_id, messages, stream=True)
        while True:
            attempts += 1
            client = self._new_client()
            try:
                request = client.build_request(
                    "POST",
                    self._completions_url(),
                    json=payload,
                    headers=self._headers("text/event-stream"),
                )
                response = await client.send(request, stream=True)
            except asyncio.CancelledError:
                await client.aclose()
                raise
            except httpx.TimeoutException:
                await client.aclose()
                error = LLMTimeoutError(
                    "The AI provider did not respond in time. Please try again."
                )
            except httpx.TransportError:
                await client.aclose()
                error = LLMNetworkError(
                    "The AI provider could not be reached. Please try again."
                )
            except httpx.HTTPError:
                await client.aclose()
                raise LLMProviderError(
                    "The AI request could not be completed."
                )
            else:
                if response.status_code < 400:
                    log_event(
                        "llm_stream_opened",
                        request_id=request_id,
                        model=self.settings.model,
                        provider_status=response.status_code,
                        attempts=attempts,
                        duration_ms=round(
                            (time.perf_counter() - started) * 1000, 2
                        ),
                    )
                    return LLMStream(
                        client=client,
                        response=response,
                        model=self.settings.model,
                        request_id=request_id,
                    )
                error = self._error_from_status(response)
                await response.aclose()
                await client.aclose()

            if not error.retryable or attempts > self.settings.max_retries:
                self._log_failed(request_id, error, attempts, stream=True)
                raise error
            await self._retry_wait(
                error,
                attempts,
                request_id=request_id,
                stream=True,
            )

    # -- internals ----------------------------------------------------------

    def _ensure_configured(self) -> None:
        if not self.settings.api_key:
            raise LLMNotConfiguredError(
                "The AI assistant is not configured on the server. "
                "Set VJ_LLM_API_KEY and restart the API."
            )

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        if not messages:
            raise ValueError("At least one message is required.")

    def _completions_url(self) -> str:
        return f"{self.settings.base_url}/{CHAT_COMPLETIONS_PATH}"

    def _new_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=self.settings.timeout_seconds,
            write=self.settings.timeout_seconds,
            pool=self.settings.connect_timeout_seconds,
        )
        return httpx.AsyncClient(
            timeout=timeout,
            transport=self._transport,
            follow_redirects=False,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=0),
        )

    def _headers(self, accept: str) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "Content-Type": "application/json",
            "User-Agent": f"VJ-Assist-AI/{APP_VERSION}",
        }
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _payload(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": stream,
        }

    def _error_from_status(self, response: httpx.Response) -> LLMError:
        status_code = response.status_code
        retry_after = self._retry_after_seconds(response)

        if status_code in AUTH_STATUS_CODES:
            return LLMAuthenticationError(
                "The AI provider rejected the server credentials. "
                "Check the configured API key.",
                provider_status=status_code,
            )
        if status_code == 429:
            return LLMRateLimitError(
                "The AI provider is rate limiting requests. "
                "Please try again shortly.",
                provider_status=status_code,
                retry_after_seconds=retry_after,
            )
        if status_code == 408:
            return LLMTimeoutError(
                "The AI provider timed out while handling the request.",
                provider_status=status_code,
                retry_after_seconds=retry_after,
            )
        if status_code in RETRYABLE_STATUS_CODES:
            return LLMProviderError(
                "The AI provider is temporarily unavailable. "
                "Please try again shortly.",
                provider_status=status_code,
                retry_after_seconds=retry_after,
                retryable=True,
            )
        if status_code in INVALID_REQUEST_STATUS_CODES:
            return LLMInvalidRequestError(
                "The AI provider rejected the request. "
                "Shorten the conversation and try again.",
                provider_status=status_code,
            )
        return LLMProviderError(
            "The AI provider returned an unexpected error.",
            provider_status=status_code,
        )

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            seconds = float(raw.strip())
        except (TypeError, ValueError):
            return None
        if seconds < 0:
            return None
        return min(seconds, MAX_RETRY_AFTER_SECONDS)

    def _retry_delay(self, error: LLMError, attempts: int) -> float:
        if error.retry_after_seconds is not None:
            return min(
                max(error.retry_after_seconds, 0.05),
                self.settings.retry_max_delay_seconds,
            )
        exponential = self.settings.retry_base_delay_seconds * (
            2 ** (attempts - 1)
        )
        return min(exponential, self.settings.retry_max_delay_seconds)

    async def _retry_wait(
        self,
        error: LLMError,
        attempts: int,
        *,
        request_id: str | None,
        stream: bool,
    ) -> None:
        delay = self._retry_delay(error, attempts)
        log_event(
            "llm_retry_scheduled",
            level=logging.WARNING,
            request_id=request_id,
            model=self.settings.model,
            attempt=attempts,
            max_retries=self.settings.max_retries,
            delay_seconds=round(delay, 3),
            error_code=error.code,
            provider_status=error.provider_status,
            stream=stream,
        )
        await self._sleep(delay)

    def _log_started(
        self,
        request_id: str | None,
        messages: list[dict[str, str]],
        *,
        stream: bool,
    ) -> None:
        log_event(
            "llm_request_started",
            request_id=request_id,
            model=self.settings.model,
            provider_host=self.settings.provider_host,
            message_count=len(messages),
            total_characters=sum(
                len(message.get("content", "")) for message in messages
            ),
            stream=stream,
        )

    def _log_completed(
        self,
        request_id: str | None,
        completion: LLMCompletion,
        started: float,
        *,
        attempts: int,
        stream: bool,
    ) -> None:
        usage = completion.usage or {}
        log_event(
            "llm_request_completed",
            request_id=request_id,
            model=completion.model,
            provider_status=completion.provider_status,
            finish_reason=completion.finish_reason,
            completion_characters=len(completion.content),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            attempts=attempts,
            stream=stream,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def _log_retryable_failure(
        self,
        request_id: str | None,
        error: LLMError,
        attempts: int,
    ) -> None:
        log_event(
            "llm_request_failed",
            level=logging.WARNING,
            request_id=request_id,
            model=self.settings.model,
            error_code=error.code,
            attempts=attempts,
            retryable=True,
            duration_exhausted=attempts > self.settings.max_retries,
        )

    def _log_failed(
        self,
        request_id: str | None,
        error: LLMError,
        attempts: int,
        *,
        stream: bool,
    ) -> None:
        log_event(
            "llm_request_failed",
            level=(
                logging.ERROR
                if error.http_status >= 500
                else logging.WARNING
            ),
            request_id=request_id,
            model=self.settings.model,
            error_code=error.code,
            provider_status=error.provider_status,
            attempts=attempts,
            retryable=error.retryable,
            stream=stream,
        )

    def _parse_completion(self, response: httpx.Response) -> LLMCompletion:
        try:
            body = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed response."
            ) from exc

        if not isinstance(body, dict):
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed response."
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMMalformedResponseError(
                "The AI provider returned a response without choices."
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed choice."
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMMalformedResponseError(
                "The AI provider returned a response without a message."
            )
        content = _extract_text_content(message.get("content"))
        if not content:
            raise LLMEmptyResponseError(
                "The AI provider returned an empty response. Please try again."
            )

        finish_reason = _safe_finish_reason(choice.get("finish_reason"))
        provider_id = _safe_identifier(body.get("id"))
        model = _safe_identifier(body.get("model")) or self.settings.model
        usage = _normalize_usage(body.get("usage"))

        return LLMCompletion(
            id=provider_id or f"chatcmpl-{uuid.uuid4().hex}",
            model=model,
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            created_at=datetime.now(timezone.utc).isoformat(),
            provider_status=response.status_code,
        )


class LLMStream:
    """Owned streaming response that turns provider SSE into chunks."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        response: httpx.Response,
        model: str,
        request_id: str | None,
    ) -> None:
        self._client = client
        self._response = response
        self._model = model
        self._request_id = request_id
        self._closed = False
        self._provider_id: str | None = None

    @property
    def provider_id(self) -> str | None:
        """Return the provider response ID if it has been seen."""
        return self._provider_id

    async def events(self) -> AsyncIterator[LLMStreamChunk]:
        """Yield content deltas and a final chunk with finish metadata."""
        provider_id: str | None = None
        model = self._model
        usage: dict[str, int] | None = None
        finish_reason: str | None = None
        saw_done = False
        content_characters = 0
        data_lines: list[str] = []

        self._provider_id = None
        try:
            async for line in self._response.aiter_lines():
                if line == "":
                    if not data_lines:
                        continue
                    payload = "\n".join(data_lines)
                    data_lines = []
                    if payload.strip() == "[DONE]":
                        saw_done = True
                        break
                    event = self._parse_event(payload)
                    provider_id = event.get("id") or provider_id
                    model = event.get("model") or model
                    usage = _normalize_usage(event.get("usage")) or usage
                    choices = event.get("choices")
                    if isinstance(choices, list) and choices:
                        choice = choices[0]
                        if isinstance(choice, dict):
                            finish_reason = (
                                _safe_finish_reason(
                                    choice.get("finish_reason")
                                )
                                or finish_reason
                            )
                            delta = _extract_delta(choice.get("delta"))
                            if delta:
                                content_characters += len(delta)
                                yield LLMStreamChunk(
                                    delta=delta,
                                    provider_id=provider_id,
                                    model=model,
                                )
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                # ``event:`` and unknown SSE fields are intentionally ignored.

            if data_lines and not saw_done:
                payload = "\n".join(data_lines)
                if payload.strip() == "[DONE]":
                    saw_done = True
                else:
                    event = self._parse_event(payload)
                    provider_id = event.get("id") or provider_id
                    model = event.get("model") or model
                    usage = _normalize_usage(event.get("usage")) or usage

            self._provider_id = provider_id
            if content_characters == 0:
                raise LLMEmptyResponseError(
                    "The AI provider returned an empty response. "
                    "Please try again."
                )
            if finish_reason is None and not saw_done:
                raise LLMStreamInterruptedError(
                    "The AI response was interrupted before it completed."
                )
            yield LLMStreamChunk(
                finish_reason=finish_reason or "stop",
                usage=usage,
                provider_id=provider_id,
                model=model,
            )
        except asyncio.CancelledError:
            raise
        except LLMError:
            raise
        except httpx.TimeoutException as exc:
            raise LLMStreamInterruptedError(
                "The AI response timed out before it completed."
            ) from exc
        except httpx.TransportError as exc:
            raise LLMStreamInterruptedError(
                "The AI connection was interrupted before the response completed."
            ) from exc
        except ValueError as exc:
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed stream."
            ) from exc
        finally:
            await self.aclose()

    def _parse_event(self, payload: str) -> dict[str, Any]:
        try:
            event = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed stream."
            ) from exc
        if not isinstance(event, dict):
            raise LLMMalformedResponseError(
                "The AI provider returned a malformed stream."
            )
        if "error" in event:
            raise LLMProviderError(
                "The AI provider reported an error while streaming."
            )
        return event

    async def aclose(self) -> None:
        """Close the upstream response and client exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._response.aclose()
        finally:
            await self._client.aclose()


def _extract_text_content(value: object) -> str:
    """Extract plain text from a string or text-part content payload."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type not in {None, "text", "output_text"}:
                continue
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts).strip()
    return ""


def _extract_delta(value: object) -> str:
    """Extract a non-empty text delta without trimming internal whitespace."""
    if not isinstance(value, dict):
        return ""
    content = value.get("content")
    if isinstance(content, str):
        return content
    return _extract_text_content(content)


def _normalize_usage(value: object) -> dict[str, int] | None:
    """Return only known, non-negative token counters from a usage object."""
    if not isinstance(value, dict):
        return None
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        raw = value.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            continue
        usage[key] = raw
    return usage or None


def _safe_finish_reason(value: object) -> str | None:
    """Return a bounded finish reason or None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text[:MAX_FINISH_REASON_LENGTH]


def _safe_identifier(value: object) -> str | None:
    """Return a bounded response identifier suitable for public output."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 200:
        return None
    return text
