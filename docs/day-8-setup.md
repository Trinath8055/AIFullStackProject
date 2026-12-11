# Day 8 setup: LLM provider, chat, streaming, and testing

This guide covers the Day 8 backend gateway and React workspace. Existing Day
1–7 setup remains valid.

## Prerequisites

- Python 3.10+ (verified on 3.14.7)
- Node.js 18+ and npm (verified on Node 24 / npm 11)
- An API key for any OpenAI-compatible chat-completions provider, **or** a local
  OpenAI-compatible server

The project is developed in:

```text
C:\Users\trina\OneDrive\Desktop\AIFullStackProject
```

## 1. Install the backend

From the project root:

```powershell
uv sync
# or, with pip:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Day 7 artifacts are already in the repository. To rebuild them:

```powershell
uv run python preprocess.py
uv run python train_model.py
uv run python train.py
uv run python model_registry.py
```

## 2. Configure the LLM

Only three values are strictly relevant to start chatting:

| Variable | Example | Purpose |
| --- | --- | --- |
| `VJ_LLM_API_KEY` | provider secret | Server-side credential. Required. |
| `VJ_LLM_BASE_URL` | `https://api.openai.com/v1` | Provider API root, **without** `/chat/completions`. |
| `VJ_LLM_MODEL` | `gpt-4o-mini` | Model identifier accepted by the provider. |

PowerShell:

```powershell
$env:VJ_LLM_API_KEY = "your-real-provider-key"
$env:VJ_LLM_BASE_URL = "https://api.openai.com/v1"
$env:VJ_LLM_MODEL = "gpt-4o-mini"
```

Bash:

```bash
export VJ_LLM_API_KEY="your-real-provider-key"
export VJ_LLM_BASE_URL="https://api.openai.com/v1"
export VJ_LLM_MODEL="gpt-4o-mini"
```

[`../.env.example`](../.env.example) lists every optional setting. The
application reads process environment variables directly; the example file is
not auto-loaded. Use your shell, IDE run configuration, Docker environment, or
process manager.

### Provider examples

| Provider | `VJ_LLM_BASE_URL` | Notes |
| --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | Standard bearer key. |
| OpenRouter | `https://openrouter.ai/api/v1` | Model names use the provider prefix, e.g. `openai/gpt-4o-mini`. |
| Groq | `https://api.groq.com/openai/v1` | Use a Groq-supported model id. |
| Together | `https://api.together.xyz/v1` | Use a Together model id. |
| Local vLLM | `http://127.0.0.1:8001/v1` | Set a local placeholder key if your server requires one. |
| LM Studio / Ollama-compatible | local `/v1` URL | Must implement `POST /chat/completions` with SSE streaming. |

Never put a real key in `config.json`, `frontend/.env`, source control, browser
storage, screenshots, or logs.

### Important validation rules

- Base URL must be `http` or `https`, include a hostname, and contain no
  embedded credentials, query string, or fragment.
- Model must start with a letter or digit and may contain `A-Z a-z 0-9 . _ : / @ -`.
- Temperature: 0–2.
- Max tokens: 1–16,384.
- Timeouts: 1–120 seconds.
- Retries: 0–5.
- Retry max delay must be at least the base delay.

Invalid values produce a structured `503 llm_configuration_error` without
echoing the invalid value.

## 3. Run the API

```powershell
uv run uvicorn app.main:app --reload
```

Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/chat/config
Invoke-RestMethod http://127.0.0.1:8000/system/status
```

`/chat/config` should report `"configured": true` when the key is visible to the
API process, and `/system/status` should report `"llm": {"status": "ready"}`.

### Test a completion

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"messages":[{"role":"user","content":"Draft a reply for a duplicate charge."}]}'
```

### Test streaming

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/chat/stream `
  -H "Content-Type: application/json" `
  -H "Accept: text/event-stream" `
  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize billing issues.\"}]}'
```

You should see `event: meta`, multiple `event: delta` blocks, and a final
`event: done`. Authentication or provider handshake failures return JSON before
the stream begins.

## 4. Install and run the frontend

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/chat`, `/system`, `/health`,
`/model-info`, `/models`, `/review-queue`, `/analysis`, `/dashboard`, `/docs`,
and `/openapi.json` to `http://127.0.0.1:8000`.

If the API runs elsewhere, set `VITE_API_BASE_URL` in a local `.env`:

```text
VITE_API_BASE_URL=http://127.0.0.1:9000
```

Do not put LLM keys in this file.

### Production build served by FastAPI

```powershell
cd frontend
npm run build
cd ..
uv run uvicorn app.main:app
```

Open <http://127.0.0.1:8000/app/>. FastAPI mounts `frontend/dist` at `/app` and
redirects `/` to the workspace. Client-side routes such as `/app/chat`,
`/app/history`, and `/app/models` fall back to `index.html`; missing files with
extensions (for example `/app/assets/missing.js`) still return `404`.

When no build exists, `/` redirects to `/docs`.

## 5. Run the tests

Backend (mocked provider; no key or network required):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# Day 8 only:
.\.venv\Scripts\python.exe -m pytest -q tests/test_day8_llm_service.py tests/test_day8_chat_api.py
```

Expected Day 8 result: **39 passed**. Full suite: **305 passed** with one
upstream Starlette/httpx deprecation warning.

Frontend:

```powershell
cd frontend
npm test
npm run typecheck
npm run build
```

Expected: **9 Vitest tests passed**, typecheck clean, production build emitted
to `frontend/dist`.

The tests inject `httpx.MockTransport` or fake streaming services. They never
call a real provider and never require a real key.

## 6. Local data and privacy

- Conversations and chat preferences are stored in browser `localStorage`.
- The backend does not persist chat messages.
- Messages are sent to the configured external provider; review your provider's
  retention policy before using real customer data.
- `/system/status`, `/chat/config`, logs, and error responses exclude the API
  key.
- The API has no authentication and is intended for local/internal use behind a
  trusted network or gateway.

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `503 llm_not_configured` | Key missing in the **API** process environment. | Set `VJ_LLM_API_KEY` and restart Uvicorn. Terminal environment changes do not affect an already-running server. |
| `503 llm_configuration_error` | Invalid `VJ_LLM_*` value. | Check `/system/status` detail and the validation rules above. |
| `502 llm_authentication_failed` | Wrong/expired provider key. | Rotate the key, update the environment, restart. |
| `429 llm_rate_limited` | Provider quota/rate limit. | Wait for `Retry-After`, reduce usage, or raise provider limits. |
| `504 llm_timeout` | Slow provider or too-low timeout. | Increase `VJ_LLM_TIMEOUT_SECONDS` up to 120. |
| `502 llm_network_error` | DNS, firewall, proxy, or wrong host. | Verify `VJ_LLM_BASE_URL` is reachable from the API host. |
| `422 llm_invalid_request` | Model name or request unsupported by provider. | Confirm the model id and provider compatibility. |
| Stream stops immediately with error event | Provider stream ended or malformed output. | Retry; inspect structured logs for `llm_stream_failed` (no prompt content is logged). |
| UI says “Assistant not configured” | `/chat/config` reports `configured: false`. | Configure the key on the server, then refresh. |
| CORS error in browser dev | Origin not listed. | Add it to `VJ_CORS_ORIGINS`, restart the API. |
| `/app/chat` missing after update | No production build or stale server. | Run `npm run build`; restart FastAPI. |
| Deep link works in dev but not production static host | Host lacks SPA fallback. | Use FastAPI `/app`, or configure a catch-all rewrite to `index.html`. |

## 8. What is mocked versus live

Mocks cover retries, error mapping, SSE parsing, stream formatting, disconnect
cleanup, validation, CORS, and secret non-disclosure. Live provider behavior —
model quality, quotas, latency, and billing — is not verified in this workspace
because no real key is present. With a valid key, use the `/chat` and
`/chat/stream` examples above for a live smoke test.
