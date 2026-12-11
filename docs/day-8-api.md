# Day 8 API reference: chat, streaming, and system status

All endpoints live in the same FastAPI application (`app.main:app`). Interactive
OpenAPI documentation is available at `/docs` and the schema at
`/openapi.json`.

Application version: **0.8.0**.

## Authentication and secrets

The API has no user authentication in this local project. The LLM provider key
is **not** an API request parameter. It is read only from the server environment
variable `VJ_LLM_API_KEY`. Requests and responses never contain the key, and it
is never logged.

## `POST /chat`

Returns a complete assistant message.

### Request

```json
{
  "conversation_id": "support-1042",
  "messages": [
    { "role": "user", "content": "My invoice was charged twice." },
    {
      "role": "assistant",
      "content": "I can help. What is the invoice number?"
    },
    { "role": "user", "content": "INV-1042." }
  ]
}
```

| Field | Required | Rules |
| --- | --- | --- |
| `messages` | yes | 1–40 messages. Only `user` and `assistant` roles. The final message must be `user`. |
| `messages[].content` | yes | Trimmed, 1–8,000 characters. |
| conversation total | — | At most 32,000 characters. |
| `conversation_id` | no | 1–100 characters, starts alphanumeric, then letters, digits, `.`, `_`, `:`, `-`. Used only for safe logs. |

The server prepends its own system prompt. Clients cannot supply a `system`
message.

### Response `200`

```json
{
  "id": "chatcmpl-abc123",
  "model": "gpt-4o-mini",
  "message": {
    "role": "assistant",
    "content": "Ask the customer for the invoice number and the last four digits of the card."
  },
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 96,
    "total_tokens": 138
  },
  "created_at": "2026-12-11T10:00:00+00:00",
  "request_id": "8d2c..."
}
```

`usage` is `null` when the provider does not return token counts.
`request_id` echoes the accepted `X-Request-ID` (or the generated one).

### Error shape

```json
{
  "error": {
    "code": "llm_not_configured",
    "message": "The AI assistant is not configured on the server. Set VJ_LLM_API_KEY and restart the API.",
    "retryable": false,
    "request_id": "8d2c..."
  }
}
```

`retry_after_seconds` is included when the provider sends `Retry-After`. The
response also includes a `Retry-After` header when applicable.

### Retry policy

Retried with exponential backoff and a delay cap:

- HTTP `408`, `429`, `500`, `502`, `503`, `504`, `529`
- connection/read timeouts
- transport failures

Never retried: `400`, `401`, `403`, `404`, `409`, `413`, `422`, missing
configuration, malformed provider responses.

### Example

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: my-request-1" \
  -d '{"messages":[{"role":"user","content":"How do I handle a duplicate charge?"}]}'
```

## `POST /chat/stream`

Streams a response as Server-Sent Events. The request body and validation rules
are identical to `POST /chat`.

### Response headers

| Header | Value |
| --- | --- |
| `Content-Type` | `text/event-stream; charset=utf-8` |
| `Cache-Control` | `no-cache, no-transform` |
| `Connection` | `keep-alive` |
| `X-Accel-Buffering` | `no` |

### Event protocol

1. `meta` — emitted before the first provider delta.
2. `delta` — one per non-empty provider chunk, with a 1-based `index`.
3. `done` — final content, finish reason, usage, provider id, model, request id.
4. `error` — terminal error event for failures after the stream opened.

```text
event: meta
data: {"request_id":"8d2c...","model":"gpt-4o-mini","created_at":"2026-12-11T10:00:00+00:00"}

event: delta
data: {"index":1,"delta":"Ask the customer"}

event: delta
data: {"index":2,"delta":" for the invoice number."}

event: done
data: {"id":"chatcmpl-abc123","model":"gpt-4o-mini","content":"Ask the customer for the invoice number.","finish_reason":"stop","usage":{"prompt_tokens":42,"completion_tokens":18,"total_tokens":60},"created_at":"2026-12-11T10:00:02+00:00","request_id":"8d2c..."}
```

A terminal error event:

```text
event: error
data: {"code":"llm_stream_interrupted","message":"The AI response was interrupted before it completed.","retryable":true,"partial_content":true,"request_id":"8d2c..."}
```

### Pre-stream failures

Configuration, validation, authentication, rate-limit, and provider handshake
failures happen before the streaming response starts. They return normal JSON
HTTP errors instead of an event stream, so clients can react with standard status
handling:

| Case | HTTP |
| --- | --- |
| Invalid request body | `422` |
| Missing server key / invalid configuration | `503` |
| Provider rejected credentials | `502` |
| Provider rate limit exhausted | `429` + `Retry-After` |
| Provider timeout | `504` |
| Provider unavailable after retries | `502` |

### Disconnect behavior

The route checks `request.is_disconnected()` before the first event and between
provider chunks. On disconnect it stops forwarding, closes the upstream
`httpx` response and client in `finally`, and logs a cancellation event without
prompt content. The frontend also aborts the fetch when the user stops or
navigates away.

### Example

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{"messages":[{"role":"user","content":"Summarize the billing issues."}]}'
```

## `GET /chat/config`

Returns non-secret model configuration:

```json
{
  "provider": "openai-compatible",
  "configured": true,
  "model": "gpt-4o-mini",
  "base_url_host": "api.openai.com",
  "temperature": 0.7,
  "max_tokens": 1024,
  "timeout_seconds": 45.0,
  "max_retries": 2,
  "streaming": true,
  "max_history_messages": 40,
  "max_message_characters": 8000,
  "max_total_characters": 32000,
  "system_prompt_configured": true
}
```

Only the provider hostname is returned, never the full URL with credentials or
query parameters, and never the API key.

## `GET /system/status`

Returns a consolidated snapshot:

```json
{
  "status": "degraded",
  "application": {
    "version": "0.8.0",
    "environment": "local",
    "uptime_seconds": 120
  },
  "llm": {
    "status": "not_configured",
    "configured": false,
    "model": "gpt-4o-mini",
    "provider_host": "api.openai.com",
    "streaming": true,
    "detail": "Set VJ_LLM_API_KEY on the server to enable chat."
  },
  "classifier": {
    "status": "ready",
    "active_version_id": "v1-initial",
    "architecture": "TF-IDF + Logistic Regression",
    "artifact_exists": true,
    "detail": null
  },
  "review_queue": {
    "status": "ready",
    "pending_count": 1,
    "total_count": 6,
    "detail": null
  },
  "checked_at": "2026-12-11T10:00:00+00:00"
}
```

`status` is `ok` only when the LLM is configured, the active classifier artifact
exists, and the review queue is readable. Otherwise it is `degraded` — the
endpoint still returns `200` so dashboards can render partial health.

## `GET /system/config`

Returns non-secret operational limits:

```json
{
  "application_version": "0.8.0",
  "config_source": "config.json",
  "review_threshold": 0.6,
  "queue_threshold": 0.65,
  "max_batch_size": 100,
  "log_level": "INFO",
  "cors_origin_count": 2
}
```

## Error codes

| Code | HTTP | Retryable | Meaning |
| --- | --- | --- | --- |
| `llm_not_configured` | 503 | no | `VJ_LLM_API_KEY` is absent. |
| `llm_configuration_error` | 503 | no | Invalid `VJ_LLM_*` value or retry delays. |
| `llm_authentication_failed` | 502 | no | Provider rejected the server credential. |
| `llm_rate_limited` | 429 | yes | Provider rate limit; may include `Retry-After`. |
| `llm_timeout` | 504 | yes | Provider request timed out. |
| `llm_network_error` | 502 | yes | Provider could not be reached. |
| `llm_provider_error` | 502 | no | Provider server error after retries, or unexpected status. |
| `llm_invalid_request` | 422 | no | Provider rejected the request body. |
| `llm_malformed_response` | 502 | no | Invalid JSON or invalid chat-completions shape. |
| `llm_empty_response` | 502 | no | Successful response with no assistant text. |
| `llm_stream_interrupted` | 502 | yes | Stream ended without completion. |
| `llm_internal_error` | — | yes | Stream-only fallback for unexpected server errors. |

Enterprise gateways may return model-not-found as `404`; this implementation maps
it to `llm_invalid_request` (`422`) and deliberately does not retry it.

## CORS

CORS is enabled only for origins in `VJ_CORS_ORIGINS` (defaults:
`http://localhost:5173`, `http://127.0.0.1:5173`). Allowed methods are `GET`,
`POST`, `OPTIONS`; allowed request headers are `Content-Type` and
`X-Request-ID`; exposed headers are `X-Request-ID` and `Retry-After`;
credentials are not allowed. Add your deployed UI origin before serving it from
a different host.

## Status codes at a glance

| Endpoint | Success | Common failures |
| --- | --- | --- |
| `POST /chat` | `200` | `422` invalid history, `429` rate limit, `502` provider, `503` config/missing key, `504` timeout |
| `POST /chat/stream` | `200` SSE | same as sync before the stream; terminal `error` event after it opens |
| `GET /chat/config` | `200` | `503` if environment configuration is invalid |
| `GET /system/status` | `200` | — (health failures are represented in the body) |
| `GET /system/config` | `200` | — |
