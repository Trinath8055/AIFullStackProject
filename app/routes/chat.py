"""Day 8 chat routes: synchronous completion, SSE streaming, and LLM config."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.logging_config import log_event
from app.schemas.chat import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ChatUsage,
    LLMConfigResponse,
    MAX_HISTORY_MESSAGES,
    MAX_MESSAGE_CHARACTERS,
    MAX_TOTAL_CHARACTERS,
)
from app.services.llm_service import (
    LLMCompletion,
    LLMError,
    LLMNotConfiguredError,
    LLMProviderError,
    LLMService,
    LLMStream,
)

router = APIRouter(tags=["Day 8 chat"])


def get_llm_service() -> LLMService:
    """FastAPI dependency factory; tests override this safely."""
    return LLMService()


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def _public_error(
    error: LLMError,
    request_id: str | None,
) -> dict[str, Any]:
    payload = error.public_payload()
    payload["request_id"] = request_id
    return {"error": payload}


def llm_error_response(
    error: LLMError,
    request_id: str | None,
) -> JSONResponse:
    """Translate a safe LLM error into a structured JSON response."""
    headers: dict[str, str] = {}
    if error.retry_after_seconds is not None:
        headers["Retry-After"] = str(
            max(1, int(round(error.retry_after_seconds)))
        )
    return JSONResponse(
        status_code=error.http_status,
        content=_public_error(error, request_id),
        headers=headers,
    )


def _provider_messages(
    service: LLMService,
    payload: ChatRequest,
) -> list[dict[str, str]]:
    """Prepend the server-owned system prompt to the validated history."""
    messages: list[dict[str, str]] = []
    system_prompt = service.settings.system_prompt.strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(
        {"role": message.role, "content": message.content}
        for message in payload.messages
    )
    return messages


def _log_unexpected(
    *,
    endpoint: str,
    request_id: str | None,
    conversation_id: str | None,
    exc: Exception,
    exc_info: bool = True,
) -> None:
    log_event(
        "llm_route_failed",
        level=logging.ERROR,
        endpoint=endpoint,
        request_id=request_id,
        conversation_id=conversation_id,
        error_type=type(exc).__name__,
        exc_info=exc_info,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Generate an assistant response",
    responses={
        422: {"description": "Invalid conversation payload"},
        429: {"description": "Provider rate limit"},
        502: {"description": "Provider failure"},
        503: {"description": "LLM is not configured"},
        504: {"description": "Provider timeout"},
    },
)
async def chat(
    payload: ChatRequest,
    request: Request,
    service: LLMService = Depends(get_llm_service),
) -> ChatResponse | JSONResponse:
    """Return one complete assistant message for a chat conversation."""
    request_id = _request_id(request)
    try:
        completion: LLMCompletion = await service.complete(
            _provider_messages(service, payload),
            request_id=request_id,
        )
    except LLMError as error:
        log_event(
            "llm_route_failed",
            level=logging.WARNING,
            endpoint="/chat",
            request_id=request_id,
            conversation_id=payload.conversation_id,
            error_code=error.code,
            provider_status=error.provider_status,
        )
        return llm_error_response(error, request_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_unexpected(
            endpoint="/chat",
            request_id=request_id,
            conversation_id=payload.conversation_id,
            exc=exc,
        )
        return llm_error_response(
            LLMProviderError(
                "The assistant could not complete the request.",
            ),
            request_id,
        )

    return ChatResponse(
        id=completion.id,
        model=completion.model,
        message=AssistantMessage(content=completion.content),
        finish_reason=completion.finish_reason,
        usage=ChatUsage(**completion.usage) if completion.usage else None,
        created_at=completion.created_at,
        request_id=request_id,
    )


@router.post(
    "/chat/stream",
    response_model=None,
    summary="Stream an assistant response with SSE",
    responses={
        422: {"description": "Invalid conversation payload"},
        503: {"description": "LLM is not configured"},
    },
)
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    service: LLMService = Depends(get_llm_service),
) -> StreamingResponse | JSONResponse:
    """Open a provider stream, then forward incremental SSE events.

    Request validation and provider handshake failures happen before the
    streaming response starts, so those cases can return normal HTTP errors.
    Failures after the stream starts are delivered as a typed ``error`` event
    and always close the upstream response.
    """
    request_id = _request_id(request)
    if not service.settings.is_configured:
        error = LLMNotConfiguredError(
            "The AI assistant is not configured on the server. "
            "Set VJ_LLM_API_KEY and restart the API."
        )
        return llm_error_response(error, request_id)

    try:
        stream = await service.open_stream(
            _provider_messages(service, payload),
            request_id=request_id,
        )
    except LLMError as error:
        log_event(
            "llm_stream_open_failed",
            level=logging.WARNING,
            endpoint="/chat/stream",
            request_id=request_id,
            conversation_id=payload.conversation_id,
            error_code=error.code,
            provider_status=error.provider_status,
        )
        return llm_error_response(error, request_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_unexpected(
            endpoint="/chat/stream",
            request_id=request_id,
            conversation_id=payload.conversation_id,
            exc=exc,
        )
        return llm_error_response(
            LLMProviderError(
                "The assistant stream could not be started.",
            ),
            request_id,
        )

    headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        generate_stream_events(
            stream=stream,
            request=request,
            request_id=request_id,
            model=service.settings.model,
            conversation_id=payload.conversation_id,
        ),
        media_type="text/event-stream",
        headers=headers,
    )


@router.get(
    "/chat/config",
    response_model=LLMConfigResponse,
    summary="Display non-secret LLM configuration",
)
def chat_config(
    service: LLMService = Depends(get_llm_service),
) -> LLMConfigResponse:
    """Return the configured model and limits without exposing credentials."""
    settings = service.settings
    return LLMConfigResponse(
        configured=settings.is_configured,
        model=settings.model,
        base_url_host=settings.provider_host,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        max_history_messages=MAX_HISTORY_MESSAGES,
        max_message_characters=MAX_MESSAGE_CHARACTERS,
        max_total_characters=MAX_TOTAL_CHARACTERS,
        system_prompt_configured=bool(settings.system_prompt.strip()),
    )


def _sse_event(event: str, data: dict[str, Any]) -> str:
    """Format one SSE event with a single-line JSON payload."""
    encoded = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"event: {event}\ndata: {encoded}\n\n"


async def generate_stream_events(
    *,
    stream: LLMStream,
    request: Request,
    request_id: str | None,
    model: str,
    conversation_id: str | None,
) -> AsyncIterator[str]:
    """Yield client SSE events while forwarding provider deltas safely."""
    started = time.perf_counter()
    parts: list[str] = []
    chunk_count = 0
    finish_reason = "stop"
    usage: dict[str, int] | None = None
    provider_id: str | None = None
    stream_model = model
    disconnected = False
    completed = False

    try:
        if await request.is_disconnected():
            disconnected = True
            return

        yield _sse_event(
            "meta",
            {
                "request_id": request_id,
                "model": stream_model,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        async for chunk in stream.events():
            if await request.is_disconnected():
                disconnected = True
                break

            provider_id = chunk.provider_id or provider_id
            stream_model = chunk.model or stream_model
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason

            if not chunk.delta:
                continue
            chunk_count += 1
            parts.append(chunk.delta)
            yield _sse_event(
                "delta",
                {"index": chunk_count, "delta": chunk.delta},
            )

        if disconnected:
            return

        content = "".join(parts)
        if not content:
            raise LLMProviderError(
                "The assistant returned an empty response. Please try again."
            )

        completed = True
        yield _sse_event(
            "done",
            {
                "id": provider_id or f"chatcmpl-{request_id or 'stream'}",
                "model": stream_model,
                "content": content,
                "finish_reason": finish_reason,
                "usage": usage,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
            },
        )
    except asyncio.CancelledError:
        disconnected = True
        raise
    except LLMError as error:
        if not disconnected:
            payload = error.public_payload()
            payload["partial_content"] = bool(parts)
            payload["request_id"] = request_id
            yield _sse_event("error", payload)
        log_event(
            "llm_stream_failed",
            level=logging.WARNING,
            endpoint="/chat/stream",
            request_id=request_id,
            conversation_id=conversation_id,
            error_code=error.code,
            provider_status=error.provider_status,
            partial_characters=sum(len(part) for part in parts),
            chunks=chunk_count,
        )
    except Exception as exc:
        _log_unexpected(
            endpoint="/chat/stream",
            request_id=request_id,
            conversation_id=conversation_id,
            exc=exc,
        )
        if not disconnected:
            yield _sse_event(
                "error",
                {
                    "code": "llm_internal_error",
                    "message": (
                        "The assistant stream failed unexpectedly. "
                        "Please try again."
                    ),
                    "retryable": True,
                    "partial_content": bool(parts),
                    "request_id": request_id,
                },
            )
    finally:
        await stream.aclose()
        content_characters = sum(len(part) for part in parts)
        if disconnected and not completed:
            log_event(
                "llm_stream_cancelled",
                endpoint="/chat/stream",
                request_id=request_id,
                conversation_id=conversation_id,
                chunks=chunk_count,
                completion_characters=content_characters,
                duration_ms=round(
                    (time.perf_counter() - started) * 1000, 2
                ),
            )
        elif completed:
            log_event(
                "llm_stream_completed",
                endpoint="/chat/stream",
                request_id=request_id,
                conversation_id=conversation_id,
                model=stream_model,
                finish_reason=finish_reason,
                chunks=chunk_count,
                completion_characters=content_characters,
                prompt_tokens=(usage or {}).get("prompt_tokens"),
                completion_tokens=(usage or {}).get("completion_tokens"),
                total_tokens=(usage or {}).get("total_tokens"),
                duration_ms=round(
                    (time.perf_counter() - started) * 1000, 2
                ),
            )
