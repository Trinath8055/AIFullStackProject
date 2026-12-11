"""Day 8 LLM service tests with fully mocked provider HTTP calls."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import httpx
import pytest

from app.services.llm_service import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMInvalidRequestError,
    LLMMalformedResponseError,
    LLMNetworkError,
    LLMNotConfiguredError,
    LLMRateLimitError,
    LLMService,
    LLMSettings,
    LLMStreamInterruptedError,
    LLMTimeoutError,
)

MESSAGES = [{"role": "user", "content": "How should I handle a duplicate charge?"}]


def _settings(**overrides: Any) -> LLMSettings:
    base = LLMSettings(
        api_key="test-secret-key",
        base_url="https://llm.example.test/v1",
        model="test-model",
        temperature=0.2,
        max_tokens=128,
        timeout_seconds=5.0,
        connect_timeout_seconds=2.0,
        max_retries=2,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=2.0,
        system_prompt="System under test.",
    )
    return replace(base, **overrides)


def _run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def _completion_body(
    content: str = "Ask the customer for the invoice number.",
    *,
    model: str = "test-model",
    finish_reason: str = "stop",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test-1",
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        },
    }


def _sse_body(*chunks: str) -> bytes:
    lines = []
    for chunk in chunks:
        lines.append(f"data: {chunk}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _service(
    handler: Any,
    *,
    settings: LLMSettings | None = None,
    sleeps: list[float] | None = None,
) -> LLMService:
    recorded_sleeps = sleeps if sleeps is not None else []

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    return LLMService(
        settings or _settings(),
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
    )


def test_complete_sends_authenticated_request_and_returns_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["accept"] = request.headers.get("Accept")
        captured["body"] = request.content
        return httpx.Response(200, json=_completion_body())

    service = _service(handler)
    completion = _run(service.complete(MESSAGES, request_id="req-1"))

    assert captured["url"] == "https://llm.example.test/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-secret-key"
    assert captured["accept"] == "application/json"
    assert b'"stream":false' in captured["body"]
    assert b'"model":"test-model"' in captured["body"]
    assert completion.content == "Ask the customer for the invoice number."
    assert completion.finish_reason == "stop"
    assert completion.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert "test-secret-key" not in repr(completion)


def test_complete_retries_server_errors_with_exponential_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json=_completion_body())

    service = _service(handler, sleeps=sleeps)
    completion = _run(service.complete(MESSAGES))

    assert completion.content
    assert attempts == 3
    assert sleeps == pytest.approx([0.5, 1.0])


def test_rate_limit_is_retried_then_surfaces_as_429_error() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "1"},
            json={"error": {"message": "slow down"}},
        )

    service = _service(handler, sleeps=sleeps)

    with pytest.raises(LLMRateLimitError) as caught:
        _run(service.complete(MESSAGES))

    error = caught.value
    assert attempts == 3
    assert sleeps == pytest.approx([1.0, 1.0])
    assert error.http_status == 429
    assert error.retryable is True
    assert error.retry_after_seconds == pytest.approx(1.0)


def test_invalid_api_key_is_not_retried() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    service = _service(handler, sleeps=sleeps)

    with pytest.raises(LLMAuthenticationError) as caught:
        _run(service.complete(MESSAGES))

    assert attempts == 1
    assert sleeps == []
    assert caught.value.http_status == 502
    assert "test-secret-key" not in caught.value.message


def test_invalid_request_is_not_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": {"message": "bad body"}})

    service = _service(handler)

    with pytest.raises(LLMInvalidRequestError) as caught:
        _run(service.complete(MESSAGES))

    assert attempts == 1
    assert caught.value.http_status == 422


def test_timeout_is_retried_then_reported() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("provider timed out", request=request)

    service = _service(handler, sleeps=sleeps)

    with pytest.raises(LLMTimeoutError) as caught:
        _run(service.complete(MESSAGES))

    assert attempts == 3
    assert sleeps == pytest.approx([0.5, 1.0])
    assert caught.value.http_status == 504
    assert caught.value.retryable is True


def test_network_error_is_retried_then_reported() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused", request=request)

    service = _service(handler)

    with pytest.raises(LLMNetworkError) as caught:
        _run(service.complete(MESSAGES))

    assert attempts == 3
    assert caught.value.retryable is True


def test_missing_api_key_fails_before_any_network_call() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=_completion_body())

    service = _service(handler, settings=_settings(api_key=None))

    with pytest.raises(LLMNotConfiguredError) as caught:
        _run(service.complete(MESSAGES))

    assert called is False
    assert caught.value.http_status == 503
    assert caught.value.code == "llm_not_configured"


def test_malformed_json_response_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"not-json",
            headers={"content-type": "application/json"},
        )

    service = _service(handler)

    with pytest.raises(LLMMalformedResponseError):
        _run(service.complete(MESSAGES))


def test_response_without_choices_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "x", "choices": []})

    service = _service(handler)

    with pytest.raises(LLMMalformedResponseError):
        _run(service.complete(MESSAGES))


def test_empty_content_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion_body("   "))

    service = _service(handler)

    with pytest.raises(LLMEmptyResponseError) as caught:
        _run(service.complete(MESSAGES))

    assert caught.value.http_status == 502


def test_invalid_environment_configuration_is_reported_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.llm_service.config.LLM_BASE_URL",
        "https://api.openai.com/v1",
    )
    monkeypatch.setenv("VJ_LLM_BASE_URL", "ftp://not-http")

    with pytest.raises(LLMConfigurationError) as caught:
        LLMSettings.from_environment()

    assert "VJ_LLM" in caught.value.message
    assert "not-http" not in caught.value.message


def test_stream_parses_incremental_chunks_and_final_metadata() -> None:
    body = _sse_body(
        '{"id":"stream-1","model":"test-model","choices":[{"delta":{"content":"Ask "},"finish_reason":null}]}',
        '{"id":"stream-1","model":"test-model","choices":[{"delta":{"content":"for the invoice."},"finish_reason":null}]}',
        '{"id":"stream-1","model":"test-model","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":5,"total_tokens":9}}',
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    service = _service(handler)

    async def collect() -> list[Any]:
        stream = await service.open_stream(MESSAGES, request_id="stream-req")
        try:
            return [chunk async for chunk in stream.events()]
        finally:
            await stream.aclose()

    chunks = _run(collect())

    assert [chunk.delta for chunk in chunks[:-1]] == [
        "Ask ",
        "for the invoice.",
    ]
    final = chunks[-1]
    assert final.delta == ""
    assert final.finish_reason == "stop"
    assert final.usage == {
        "prompt_tokens": 4,
        "completion_tokens": 5,
        "total_tokens": 9,
    }
    assert final.provider_id == "stream-1"


def test_stream_interruption_without_finish_is_reported() -> None:
    body = (
        'data: {"id":"stream-2","model":"test-model","choices":'
        '[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    service = _service(handler)

    async def consume() -> None:
        stream = await service.open_stream(MESSAGES)
        async for _ in stream.events():
            pass

    with pytest.raises(LLMStreamInterruptedError):
        _run(consume())


def test_stream_retries_before_first_token() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            content=_sse_body(
                '{"id":"stream-3","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}'
            ),
            headers={"content-type": "text/event-stream"},
        )

    service = _service(handler, sleeps=sleeps)

    async def consume() -> list[str]:
        stream = await service.open_stream(MESSAGES)
        try:
            return [chunk.delta async for chunk in stream.events() if chunk.delta]
        finally:
            await stream.aclose()

    assert _run(consume()) == ["ok"]
    assert attempts == 2
    assert sleeps == pytest.approx([0.5])


def test_stream_does_not_retry_invalid_credentials() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error": {"message": "invalid"}})

    service = _service(handler)

    with pytest.raises(LLMAuthenticationError):
        _run(service.open_stream(MESSAGES))

    assert attempts == 1
